import torch

from pickplace_rl_mobile.bc_finetune import bc_loss


def test_weight_one_is_plain_mse():
    torch.manual_seed(0)
    pred, target = torch.randn(32, 7), torch.randn(32, 7)
    assert torch.allclose(bc_loss(pred, target), torch.nn.functional.mse_loss(pred, target))


def test_weight_only_hits_the_gripper_where_the_label_closes():
    target = torch.zeros(2, 7)
    target[0, -1] = 1.0   # close label
    target[1, -1] = -1.0  # open label
    pred = target.clone()
    pred[:, -1] = 0.0     # both miss the gripper by 1
    plain = bc_loss(pred, target, 1.0)
    heavy = bc_loss(pred, target, 5.0)
    # only the close sample is scaled: (5 + 1) / 14 against (1 + 1) / 14
    assert torch.isclose(plain, torch.tensor(2 / 14))
    assert torch.isclose(heavy, torch.tensor(6 / 14))


def test_arm_error_is_not_scaled():
    target = torch.zeros(1, 7)
    target[0, -1] = 1.0
    pred = target.clone()
    pred[0, 0] = 1.0      # arm miss only
    assert torch.isclose(bc_loss(pred, target, 9.0), torch.tensor(1 / 7))
