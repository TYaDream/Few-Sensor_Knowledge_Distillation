"""Evaluate or train FSKD on the two public electronic nose datasets."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fskd.data import ROOT, get_batch, load_data, load_spec
from fskd.models import build_model, feature_projector
from fskd.relations import CLASS_TEMPERATURE, NEIGHBOR_COUNT, distillation_loss, make_targets
from fskd.teacher import TeacherObjective, learning_rate


WEIGHT_GRID = (.25, .5, 1., 2., 4., 8.)
WEIGHT = .3


def forward(model, x, classification):
    return model(x) if classification else model(x)[0]


@torch.inference_mode()
def score(model, dataset, spec, device, split_name, batch_size, teacher=False):
    model.eval()
    classification = spec['dataset'] == 'classification'
    rows = dataset[2][split_name]
    total = 0 if classification else torch.zeros(2, dtype=torch.float64, device=device)
    for offset in range(0, len(rows), batch_size):
        x, labels = get_batch(dataset, spec, rows[offset:offset + batch_size], device, teacher=teacher)
        if classification and teacher:
            channel = spec['channel']
            x = torch.cat((x, x[:, channel:channel + 1]), dim=1)
        output = forward(model, x, classification)
        if classification:
            total += (output.argmax(-1) == labels).sum().item()
        else:
            total += (output.double() - labels.double()).square().sum(0)
    if classification:
        return total / len(rows)
    return (total / len(rows)).sqrt().mean().item()


def load_weights(path):
    return torch.load(path, map_location='cpu', weights_only=True)


@torch.no_grad()
def cache_teacher(teacher, dataset, spec, device):
    classification = spec['dataset'] == 'classification'
    channel = spec['channel']
    waves, _ = get_batch(dataset, spec, dataset[2]['train'], device, teacher=True)

    def evaluate(view):
        if classification:
            full = torch.cat((view, view[:, channel:channel + 1]), dim=1)
            features = teacher.encoder(full)[0]
            predictions = (teacher.decoder(features) / CLASS_TEMPERATURE).softmax(-1)
        else:
            predictions, features, _ = teacher(view)
        return torch.cat((predictions, features), dim=-1)

    return make_targets(waves, channel, evaluate, spec['seed'])


def train_student(dataset, spec, device, teacher_targets, k, epochs):
    classification = spec['dataset'] == 'classification'
    batch = 128 if classification else 256
    seed = spec['seed']
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    student = build_model(spec).to(device)
    projector = feature_projector().to(device)
    parameters = [tuple(student.parameters()), tuple(projector.parameters())]
    optimizer = torch.optim.Adam([{'params': group} for group in parameters], lr=.001)
    train_ids = dataset[2]['train']
    n_steps = math.ceil(len(train_ids) / batch)
    head = student.decoder.mlp if classification else student.head
    tau = spec['relation_temperature']
    history = []
    for epoch in range(1, epochs + 1):
        student.train()
        lr = learning_rate(epoch, epochs, classification, .001)
        epoch_seed = seed * 100000 + epoch if classification else seed + epoch * 100003
        for group in optimizer.param_groups:
            group['lr'] = lr
        generator = torch.Generator(device=device).manual_seed(epoch_seed)
        order = torch.randperm(len(train_ids), device=device, generator=generator)
        if not classification:
            order = torch.cat((order, order[:n_steps * batch - len(order)]))
        random_scores = torch.rand((n_steps, batch), generator=generator, device=device)
        for index, rows in enumerate(order.split(batch)):
            x, labels = get_batch(dataset, spec, train_ids[rows.cpu().numpy()], device)
            prediction = forward(student, x, classification)
            supervised = F.cross_entropy(prediction, labels) if classification else F.mse_loss(prediction, labels)
            loss = supervised
            if len(rows) > NEIGHBOR_COUNT:
                if classification:
                    relation_ids = random_scores[index, :len(rows)].argsort()[:64]
                else:
                    relation_ids = random_scores[index].topk(64).indices
                if classification:
                    y = F.one_hot(labels[relation_ids], num_classes=10).to(prediction.dtype)
                    signal = (prediction[relation_ids] / CLASS_TEMPERATURE).softmax(-1)
                    wave = x[relation_ids, 0]
                    transfer_scale = CLASS_TEMPERATURE ** 2
                else:
                    y = labels[relation_ids]
                    signal = prediction[relation_ids]
                    wave = x[relation_ids, spec['channel']]
                    transfer_scale = 1.
                relation = distillation_loss(teacher_targets[rows[relation_ids]], wave, signal, y,
                                             projector, head, tau, classification)
                loss = supervised + WEIGHT * k * min(epoch / 10., 1.) * transfer_scale * relation
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for group in parameters:
                torch.nn.utils.clip_grad_norm_(group, 1.)
            optimizer.step()
        interval = 5 if classification else 20
        if epoch == 1 or epoch % interval == 0 or epoch == epochs:
            value = score(student, dataset, spec, device, 'val', batch)
            history.append(dict(epoch=epoch, validation=value))
            print(f"{spec['task']} seed={seed} epoch={epoch} val_{spec['metric']}={value:.6f}", flush=True)
    return student, history


def train_teacher(dataset, spec, device, epochs, out):
    seed = spec['seed']
    torch.manual_seed(seed)
    classification = spec['dataset'] == 'classification'
    parameters = spec.get('teacher_config', {})
    batch = 128 if classification else parameters.get('batch', 256)
    interval = 5 if classification else parameters.get('eval_every', 6)
    initial = parameters.get('lr', .001)
    teacher = build_model(spec, teacher=True).to(device)
    objective = TeacherObjective(teacher, spec).to(device)
    optimizer = torch.optim.Adam(objective.parameters(), lr=initial)
    train_ids = dataset[2]['train']
    history = []
    best = math.inf
    for epoch in range(1, epochs + 1):
        objective.train()
        epoch_seed = seed * 100000 + epoch if classification else seed + epoch * 100003
        rng = torch.Generator().manual_seed(epoch_seed)
        order = train_ids[torch.randperm(len(train_ids), generator=rng).numpy()]
        if not classification:
            order = np.concatenate((order, order[:(-len(order)) % batch]))
        optimizer.param_groups[0]['lr'] = learning_rate(epoch, epochs, classification, initial)
        for offset in range(0, len(order), batch):
            x, labels = get_batch(dataset, spec, order[offset:offset + batch], device, teacher=True)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(x, labels)
            loss.backward()
            if not classification:
                torch.nn.utils.clip_grad_norm_(objective.parameters(), 1.)
            optimizer.step()
        if epoch == 1 or epoch % interval == 0 or epoch == epochs:
            validation = score(teacher, dataset, spec, device, 'val', batch, teacher=True)
            history.append(dict(epoch=epoch, validation=validation))
            print(f"{spec['task']} teacher epoch={epoch} val_{spec['metric']}={validation:.6f}", flush=True)
            if (classification and epoch == epochs) or (not classification and validation < best):
                best = validation
                torch.save({k: v.detach().cpu() for k, v in teacher.state_dict().items()}, out / 'teacher.pt')
    (out / 'teacher_training.json').write_text(json.dumps(history, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('evaluate', 'train-teacher', 'train', 'grid-search'))
    parser.add_argument('--task', required=True)
    parser.add_argument('--seed', type=int, required=True, choices=(1024, 2048, 4096))
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--teacher-weights', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs')
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error('--epochs must be positive')
    device = torch.device(args.device)
    torch.set_num_threads(2)
    spec = load_spec(args.task, args.seed)
    dataset = load_data(spec)
    stem = f'{args.task}_{args.seed}'
    classification = spec['dataset'] == 'classification'
    batch = 128 if classification else 256
    if args.stage == 'evaluate':
        model = build_model(spec).to(device)
        weights = args.weights or ROOT / 'checkpoints' / f'{stem}_student.pt'
        if not weights.is_file():
            parser.error(f'Student checkpoint not found: {weights}. Supply --weights or train the task.')
        model.load_state_dict(load_weights(weights), strict=True)
        result = score(model, dataset, spec, device, 'test', batch)
        print(json.dumps(dict(task=args.task, seed=args.seed, metric=spec['metric'], score=result)))
        return

    out = args.output / stem
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == 'train-teacher':
        default_epochs = 200 if classification else spec['teacher_config'].get('teacher_epochs', 108)
        train_teacher(dataset, spec, device, args.epochs or default_epochs, out)
        return
    teacher = build_model(spec, teacher=True).eval().to(device)
    teacher_weights = args.teacher_weights or ROOT / 'checkpoints' / f'{stem}_teacher.pt'
    teacher.load_state_dict(load_weights(teacher_weights), strict=True)
    teacher_targets = cache_teacher(teacher, dataset, spec, device)
    del teacher
    grid = WEIGHT_GRID if args.stage == 'grid-search' else (spec['k'],)
    best_value = -math.inf if classification else math.inf
    for k in grid:
        student, history = train_student(dataset, spec, device, teacher_targets, k, args.epochs or 1000)
        val = history[-1]['validation']
        if (val > best_value if classification else val < best_value):
            best_value = val
            torch.save({key: value.detach().cpu() for key, value in student.state_dict().items()}, out / 'student.pt')
            record = dict(task=args.task, seed=args.seed, k=k, metric=spec['metric'], history=history)
            (out / 'training.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        del student


if __name__ == '__main__':
    main()
