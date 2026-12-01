from __future__ import annotations

from dataclasses import dataclass, fields

from torch import nn
from torchvision import models
from torchvision.models import ResNet18_Weights, VGG16_Weights


# ---------------------------------------------------------------------------
# ModelConfig
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:

    arch: str = "resnet18" # tên  kiến trúc (resnet18 / vgg16)
    num_classes: int = 10 # số lớp đầu ra (CIFAR-10 = 10)
    weights: str | None = "IMAGENET1K_V1" # tên bộ trọng số torchvision (hoặc None)
    freeze_backbone: bool = True # có đóng băng backbone hay không (chỉ train head)
    unfreeze_last_n: int = 0 # số khối cuối backbone mở khóa (Fine-Tuning)
    dropout: float = 0.0 # dropout trước head (0.0 = không dùng)
    freeze_bn_stats: bool = True # giữ BatchNorm đã đóng băng ở eval (không cập nhật running_mean/var)

    def to_dict(self) -> dict:
        """Chuyển config thành dict (phục vụ lưu config.json)."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        """Tạo ModelConfig từ dict; từ chối khóa không xác định bằng TypeError."""
        valid_names = {f.name for f in fields(cls)}
        unknown = set(d) - valid_names
        if unknown:
            raise TypeError(
                f"Khóa không được định nghĩa trong ModelConfig: {sorted(unknown)}"
            )
        return cls(**d)


# ---------------------------------------------------------------------------
# Architecture-specific helpers
#   - block extraction (VGG cần cắt từ features; ResNet có sẵn layer1..4)
#   - head accessors (fc với ResNet; classifier[6] với VGG16)
# ---------------------------------------------------------------------------

def _vgg16_conv_blocks(model: nn.Module) -> list[nn.Sequential]:
    """Chia VGG16 features thành 5 khối conv, mỗi khối kết thúc bằng MaxPool2d."""
    blocks: list[nn.Sequential] = []
    current: list[nn.Module] = []
    for module in model.features:
        current.append(module)
        if isinstance(module, nn.MaxPool2d):
            blocks.append(nn.Sequential(*current))
            current = []
    return blocks


def _resnet_blocks(model: nn.Module) -> list[nn.Module]:
    """Trả về 4 stage của ResNet-18 theo thứ tự từ nông đến sâu."""
    return [model.layer1, model.layer2, model.layer3, model.layer4]


def _get_resnet_head(model: nn.Module) -> nn.Module:
    return model.fc


def _set_resnet_head(model: nn.Module, head: nn.Module) -> None:
    model.fc = head


def _get_vgg_head(model: nn.Module) -> nn.Module:
    return model.classifier[6]


def _set_vgg_head(model: nn.Module, head: nn.Module) -> None:
    model.classifier[6] = head


# ---------------------------------------------------------------------------
# Architecture registry
#   Mỗi entry mô tả đủ để build_model làm việc mà không cần if/else theo arch.
#   Thêm kiến trúc mới = thêm 1 entry, không sửa build_model (FR-9).
# ---------------------------------------------------------------------------

ARCH_SPECS: dict[str, dict] = {
    "resnet18": {
        "factory": models.resnet18,
        "weights_enum": ResNet18_Weights,
        "blocks": _resnet_blocks,
        "num_blocks": 4,
        "get_head": _get_resnet_head,
        "set_head": _set_resnet_head,
    },
    "vgg16": {
        "factory": models.vgg16,
        "weights_enum": VGG16_Weights,
        "blocks": _vgg16_conv_blocks,
        "num_blocks": 5,
        "get_head": _get_vgg_head,
        "set_head": _set_vgg_head,
    },
}


# ---------------------------------------------------------------------------
# Validation + weights resolution
# ---------------------------------------------------------------------------

def _resolve_weights(arch: str, weights_name: str | None, weights_enum):
    """Ánh xạ tên trọng số (str) thành torchvision WeightsEnum member.

    Args:
        arch: khóa kiến trúc (chỉ dùng cho thông báo lỗi).
        weights_name: tên bộ trọng số (ví dụ ``"IMAGENET1K_V1"``) hoặc ``None``.
        weights_enum: lớp ``WeightsEnum`` tương ứng, lấy từ ``ARCH_SPECS``.
    """
    if weights_name is None:
        return None
    try:
        return weights_enum[weights_name]
    except (KeyError, AttributeError) as exc:
        raise ValueError(
            f"Không xác định được trọng số '{weights_name}' cho kiến trúc '{arch}'."
        ) from exc


def _validate(cfg: ModelConfig) -> None:
    if cfg.arch not in ARCH_SPECS:
        raise ValueError(
            f"Kiến trúc không hỗ trợ: '{cfg.arch}'. "
            f"Hãy chọn một trong {sorted(ARCH_SPECS)}."
        )

    spec = ARCH_SPECS[cfg.arch]

    if cfg.unfreeze_last_n < 0:
        raise ValueError(
            f"unfreeze_last_n không được âm (đã nhận {cfg.unfreeze_last_n})."
        )
    # VGG16 có 5 conv block (cắt tại MaxPool), ResNet-18 có 4 stage (layer1..4).
    # Giới hạn khác nhau → đọc từ spec["num_blocks"], không hardcode.
    if cfg.unfreeze_last_n > spec["num_blocks"]:
        raise ValueError(
            f"unfreeze_last_n={cfg.unfreeze_last_n} vượt quá số khối của "
            f"'{cfg.arch}' ({spec['num_blocks']})."
        )
    if not (0.0 <= cfg.dropout < 1.0):
        raise ValueError(f"dropout phải nằm trong [0, 1) (đã nhận {cfg.dropout}).")
    if not cfg.freeze_backbone and cfg.unfreeze_last_n > 0:
        raise ValueError(
            "Không thể kết hợp freeze_backbone=False với unfreeze_last_n>0. "
            "Dùng freeze_backbone=True, unfreeze_last_n=N cho Fine-Tuning."
        )


# ---------------------------------------------------------------------------
# Head replacement + head param lookup
# ---------------------------------------------------------------------------

def _replace_head(model: nn.Module, cfg: ModelConfig, spec: dict) -> None:
    """Thay lớp phân loại cuối (head) bằng head mới cho ``cfg.num_classes``.

    Head gốc được lấy qua ``spec['get_head']``, head mới được gán qua
    ``spec['set_head']``. Nhờ vậy hàm không cần if/else theo ``cfg.arch``.
    """
    old_head = spec["get_head"](model)
    in_features = old_head.in_features

    new_head: nn.Module
    if cfg.dropout > 0:
        new_head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(in_features, cfg.num_classes),
        )
    else:
        new_head = nn.Linear(in_features, cfg.num_classes)

    spec["set_head"](model, new_head)


def _head_params(model: nn.Module, arch: str) -> list[nn.Parameter]:
    """Trả về danh sách tham số của head native (fc hoặc classifier[6])."""
    if arch not in ARCH_SPECS:
        raise AttributeError(f"Không hỗ trợ kiến trúc '{arch}'.")
    head = ARCH_SPECS[arch]["get_head"](model)
    return list(head.parameters())


# ---------------------------------------------------------------------------
# build_model
# ---------------------------------------------------------------------------

def build_model(cfg: ModelConfig) -> nn.Module:
    """Xây dựng mô hình torchvision native đã adapt cho CIFAR-10.

    Luồng:
      1. validate cfg
      2. nạp model torchvision native (resnet18 / vgg16) với weights
      3. nếu ``freeze_backbone``: ``requires_grad=False`` cho toàn bộ tham số
      4. thay head native: ``resnet18.fc`` / ``vgg16.classifier[6]``
         (head mới luôn trainable)
      5. nếu ``unfreeze_last_n > 0``: mở khóa N khối cuối backbone
    """
    _validate(cfg)
    spec = ARCH_SPECS[cfg.arch]

    resolved = _resolve_weights(cfg.arch, cfg.weights, spec["weights_enum"])
    model = spec["factory"](weights=resolved)

    # Đóng băng toàn bộ trước khi thay head để head mới luôn trainable.
    if cfg.freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    _replace_head(model, cfg, spec)

    # Mở khóa N khối cuối backbone (Fine-Tuning).
    if cfg.unfreeze_last_n > 0:
        blocks = spec["blocks"](model)
        for block in blocks[-cfg.unfreeze_last_n:]:
            for param in block.parameters():
                param.requires_grad = True

    return model


# ---------------------------------------------------------------------------
# Train mode (BatchNorm handling)
# ---------------------------------------------------------------------------

def set_train_mode(model: nn.Module, cfg: ModelConfig) -> None:
    """Đặt model về train, nhưng giữ BatchNorm đã đóng băng ở eval.

    Lý do: ``requires_grad=False`` không ngăn BN cập nhật ``running_mean/var``
    khi model ở ``train()``. Hàm này kéo các BN có *toàn bộ tham số bị đóng
    băng* về ``eval()`` để giữ thống kê pretrained.
    """
    model.train()
    if cfg.freeze_bn_stats:
        for module in model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                params = list(module.parameters(recurse=False))
                if not params or all(not p.requires_grad for p in params):
                    module.eval()


# ---------------------------------------------------------------------------
# Parameter groups for optimizer
# ---------------------------------------------------------------------------

def get_param_groups(
    model: nn.Module,
    cfg: ModelConfig,
    lr_head: float,
    lr_backbone: float,
) -> list[dict]:
    """Tạo nhóm tham số cho optimizer với LR riêng cho head và backbone.

    - Group 1: tham số trainable của head (``lr_head``).
    - Group 2 (chỉ khi có backbone trainable): phần còn lại (``lr_backbone``).

    Không tạo nhóm rỗng, không trùng, không bỏ sót.
    """
    head_ids = {id(p) for p in _head_params(model, cfg.arch)}

    head_params: list[nn.Parameter] = []
    backbone_params: list[nn.Parameter] = []

    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in head_ids:
            head_params.append(p)
        else:
            backbone_params.append(p)

    groups: list[dict] = []
    if head_params:
        groups.append({"params": head_params, "lr": lr_head})
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr_backbone})

    return groups


# ---------------------------------------------------------------------------
# Parameter statistics
# ---------------------------------------------------------------------------

def count_params(model: nn.Module) -> dict:
    """Trả về ``{total, trainable, frozen}`` cho mô hình."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}