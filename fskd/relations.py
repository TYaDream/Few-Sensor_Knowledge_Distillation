"""Shared-background selection and joint relation distillation for FSKD."""

import math

import torch
from torch import nn
from torch.nn import functional as F


BACKGROUND_COUNT = 24
NEIGHBOR_COUNT = 8
CLASS_TEMPERATURE = 2.0


def visible_spectrum(wave):
    spectrum = torch.fft.rfft(wave, norm='ortho')
    return torch.cat((spectrum[:, :1].real, spectrum[:, 1:].abs()), dim=-1)


@torch.no_grad()
def make_targets(waveforms, channel, evaluate, seed):
    """Evaluate each training example against the same sampled sensor backgrounds."""
    rng = torch.Generator(device=waveforms.device).manual_seed(seed + 701)
    donors = torch.randperm(len(waveforms), device=waveforms.device, generator=rng)[:BACKGROUND_COUNT]
    spectrum = visible_spectrum(waveforms[:, channel])
    distance = torch.cdist(spectrum, spectrum[donors], compute_mode='donot_use_mm_for_euclid_dist')
    local_scale = distance.kthvalue(4, dim=-1, keepdim=True).values.clamp_min(1e-6)
    log_affinity = -distance / local_scale
    references = []
    backgrounds = waveforms[donors].unbind(0)
    for block in waveforms.split(64):
        views = []
        for background in backgrounds:
            view = background.expand_as(block).clone()
            view[:, channel] = block[:, channel]
            views.append(evaluate(view))
        references.append(torch.stack(views, dim=1))
    return torch.cat((torch.cat(references), log_affinity[..., None]), dim=-1)


def relation_affinity(wave):
    magnitude = visible_spectrum(wave)
    magnitude = magnitude - magnitude.mean(0)
    norm = magnitude.square().sum(-1)
    distance = (norm[:, None] + norm[None, :] - 2. * (magnitude @ magnitude.T)).clamp_min(0.).sqrt()
    distinct = ~torch.eye(len(wave), dtype=torch.bool, device=wave.device)
    radius = distance.masked_fill(~distinct, float('inf')).kthvalue(NEIGHBOR_COUNT, dim=-1, keepdim=True).values
    return (-distance / radius.clamp_min(1e-6)).masked_fill(~distinct, -1e4).softmax(-1)


def context_confidence(mean, contrast, weights):
    second_moment = (weights * contrast.square()).sum(-2)
    return (mean.square() / second_moment.clamp_min(1e-16)).clamp_max(1.)


def selection_utility(teacher, student, labels, contexts, classification):
    label_delta = labels.unsqueeze(-2) - labels.unsqueeze(-3)
    teacher_delta = teacher.unsqueeze(-3) - teacher.unsqueeze(-4)
    student_delta = student.unsqueeze(-2) - student.unsqueeze(-3)
    if classification:
        axes = F.normalize(label_delta, dim=-1, eps=1e-8)
        teacher_edge = (teacher_delta * axes.unsqueeze(-2)).sum(-1, keepdim=True)
        student_edge = (student_delta * axes).sum(-1, keepdim=True)
        goal = label_delta.ne(0.).any(-1, keepdim=True).to(teacher.dtype)
    else:
        direction = label_delta.sign()
        teacher_edge = teacher_delta * direction.unsqueeze(-2)
        student_edge = student_delta * direction
        goal = label_delta.abs()
    weights = contexts.unsqueeze(-1)
    teacher_mean = (weights * teacher_edge).sum(-2)
    reliability = context_confidence(teacher_mean.clamp_min(0.), teacher_edge, weights)
    if classification:
        scale = labels.shape[-1] / math.sqrt(2.)
        teacher_mean = (teacher_mean * scale).tanh()
        student_edge = (student_edge * scale).tanh()
    gain = ((student_edge - goal).abs() - (teacher_mean - goal).abs()).clamp_min(0.)
    return (reliability * gain).mean(-1)


@torch.no_grad()
def relation_targets(cache, wave, student, labels, classification):
    mass, neighbors = relation_affinity(wave).topk(NEIGHBOR_COUNT, dim=-1)
    outputs = labels.shape[-1]
    scores, latent, affinity = cache[..., :outputs], cache[..., outputs:-1], cache[..., -1]
    options = affinity[neighbors]
    contexts = (affinity[:, None, None] + options[:, :, None] + options[:, None, :]).softmax(-1)
    utility = selection_utility(scores[neighbors], student[neighbors], labels[neighbors], contexts, classification)
    distinct = ~torch.eye(NEIGHBOR_COUNT, device=wave.device, dtype=torch.bool)
    scale = utility.sum(-1, keepdim=True) / (NEIGHBOR_COUNT - 1)
    preference = mass[:, None, :] * (1. + utility / scale.clamp_min(1e-8))
    partner_index = preference.masked_fill(~distinct, -1.).argmax(-1)
    partners = neighbors.gather(1, partner_index)
    weights = (affinity[:, None] + affinity[neighbors] + affinity[partners]).softmax(-1)
    endpoints = torch.stack((neighbors, partners), dim=-1)
    contrast = scores[:, None, None] - scores[endpoints]
    target = (contrast * weights[:, :, None, :, None]).sum(-2)
    contexts = torch.stack((latent[:, None].expand_as(latent[neighbors]), latent[neighbors], latent[partners]), dim=-2)
    projected_context = (contexts * weights[..., None, None]).sum(2)
    mass = mass + mass.gather(1, partner_index)
    return endpoints, projected_context, target, contrast, weights[:, :, None, :, None], mass / mass.sum(-1, keepdim=True).clamp_min(1e-8)


def centered_logits(scores):
    return (scores - scores.mean(-1, keepdim=True)) / scores.shape[-1]


def log_probabilities_to_scores(probabilities):
    return centered_logits(probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log())


def relation_head(head, features):
    for layer in head:
        if not isinstance(layer, nn.Dropout):
            features = layer(features)
    return features


def distillation_loss(teacher, wave, student, labels, projector, head, temperature, classification):
    if classification:
        outputs = labels.shape[-1]
        teacher = torch.cat((log_probabilities_to_scores(teacher[..., :outputs]), teacher[..., outputs:]), dim=-1)
        student = log_probabilities_to_scores(student)
    endpoints, contexts, target, contrast, weights, mass = relation_targets(teacher, wave, student, labels, classification)
    projected = relation_head(head, projector(contexts))
    label_delta = labels[:, None, None] - labels[endpoints]
    confidence = context_confidence(target, contrast, weights)
    if classification:
        axes = label_delta * (2. ** -.5)
        active = axes != 0.
        cross_class = active.any(-1, keepdim=True)
        margin = (contrast * axes.unsqueeze(-2)).sum(-1, keepdim=True)
        margin_mean = (weights * margin).sum(-2)
        target = torch.where(cross_class, margin_mean * axes, target)
        confidence = torch.where(cross_class, context_confidence(margin_mean.clamp_min(0.), margin, weights) * active, confidence)
        projected = centered_logits(projected / CLASS_TEMPERATURE)
    else:
        confidence = confidence * ((target * label_delta >= 0.) | (label_delta == 0.))
    original = torch.cat((student[:, None, None].expand_as(projected[:, :, :1]), student[endpoints]), dim=-2)
    differences = torch.stack((original[:, :, :1] - projected, projected[:, :, :1] - original))
    if classification:
        edges = differences[..., 1:, :]
        margins = (edges * axes).sum(-1, keepdim=True) * axes
        differences = torch.cat((differences[..., :1, :], torch.where(cross_class, margins, edges)), dim=-2)
    prior = F.pad(confidence, (0, 0, 1, 0), value=1.).clamp_min(1e-6).log()
    teacher_logp = F.pad(F.pad(target / temperature, (0, 0, 1, 0)) + prior, (0, 0, 1, 0)).log_softmax(-2)
    student_logp = F.pad(differences / temperature + prior, (0, 0, 1, 0)).log_softmax(-2)
    divergence = (teacher_logp.exp() * (teacher_logp - student_logp)).sum(-2)
    local_scale = 4. * temperature ** 2 / .1
    return local_scale * (4. / 9.) * (divergence * mass[..., None]).sum() / student.numel()
