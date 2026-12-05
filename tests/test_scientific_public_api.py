"""CPU smoke tests of the clean scientific research interfaces."""
import torch
from modeling.losses.foreground_preservation import positive_teacher_penalty, positive_preservation_penalty

def test_teacher_preservation_is_zero_on_unchanged_teacher():
    native=torch.tensor([[[[2.,0.],[-2.,-1024.]]]])
    target=torch.ones_like(native)
    assert positive_teacher_penalty(native,native,target).item()==0
    assert positive_preservation_penalty(native,native,target).item()==0
