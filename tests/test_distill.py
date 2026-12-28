"""Distillation loss of the specialist trainer (scripts/train_specialist.py)."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from train_specialist import distill_loss  # noqa: E402


def test_distill_loss_is_minimal_when_student_matches_teacher():
    teacher = torch.tensor([[2.0, -3.0, 0.0]])
    student = teacher.clone().requires_grad_()
    matched = distill_loss(student, teacher)
    matched.backward()
    assert torch.allclose(student.grad, torch.zeros_like(student), atol=1e-6)
    assert distill_loss(-teacher, teacher) > matched
