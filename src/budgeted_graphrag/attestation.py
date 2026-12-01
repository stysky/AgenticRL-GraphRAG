"""Verify the Q/V tensors actually loaded from the frozen checkpoint."""
from hashlib import sha256
from pathlib import Path

from agrag_v2.contracts import require

LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)


def tensor_sha(tensor):
    import torch

    return sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class P3AdapterAttestation:
    def check_p3_active_adapter(self, adapter_id, directory):
        """Read the packed Q/V buffers used by the actual GPU worker."""
        import torch
        from safetensors.torch import load_file

        manager = self.model_runner.lora_manager._adapter_manager
        require(manager.lora_index_to_id.count(adapter_id) == 1, "Adapter is absent from live GPU slots")
        slot = manager.lora_index_to_id.index(adapter_id)
        disk = load_file(str(Path(directory) / "adapter_model.safetensors"))
        require(len(disk) == 32, "Unexpected on-disk P3 adapter tensor count")
        attested = {}
        for i in LAYERS:
            suffix = f"layers.{i}.self_attn.qkv_proj"
            module, = [m for n, m in manager.modules.items() if n.endswith(suffix)]
            require(len(module.lora_a_stacked) == len(module.lora_b_stacked) == 3, "Not a three-slice Q/K/V buffer")
            require(not torch.count_nonzero(module.lora_a_stacked[1][slot]).item() and
                    not torch.count_nonzero(module.lora_b_stacked[1][slot]).item(), "Unexpected K LoRA increment")
            for part, j in (("q", 0), ("v", 2)):
                for tag, stack in (("A", module.lora_a_stacked[j]), ("B", module.lora_b_stacked[j])):
                    target = f"layers.{i}.self_attn.{part}_proj.lora_{tag}.weight"
                    key, = [n for n in disk if n.endswith(target)]
                    source = disk[key].to(stack.dtype)
                    if tag == "B":
                        source = source * 2
                    active = stack[slot, 0]
                    actual = active[:source.shape[0], :source.shape[1]]
                    require(active.is_cuda and actual.shape == source.shape and tensor_sha(actual) == tensor_sha(source),
                            f"Adapter GPU buffer differs at {target}")
                    attested[target] = tensor_sha(actual)
        return attested
