import gc

from .merger import Merger
from .utils import *

class TaskArithmetic(Merger):
    def __init__(self, base_model, ft_models, save_path):
        super().__init__(base_model, ft_models, save_path)

    def merge(self, **kwargs):
        scaling_coef = kwargs['scaling_coef']
        task_vectors = [get_task_vector(ft_model, self.base_model) for ft_model in self.ft_ckpts]
        merged_tv = scaling_coef * sum(task_vectors)
        merged_model = vector_to_state_dict(merged_tv, self.base_model)

        merged_model.save_pretrained(self.save_path)
        self.tokenizer.save_pretrained(self.save_path)

    def merge_many(self, scaling_coefs, save_paths):
        if len(scaling_coefs) != len(save_paths):
            raise ValueError("scaling_coefs and save_paths must have the same length.")

        task_vectors = [get_task_vector(ft_model, self.base_model) for ft_model in self.ft_ckpts]
        unit_tv = sum(task_vectors).detach().cpu()
        del task_vectors
        self.ft_ckpts = []
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        try:
            for scaling_coef, save_path in zip(scaling_coefs, save_paths):
                merged_tv = scaling_coef * unit_tv
                add_vector_to_model_inplace(merged_tv, self.base_model)
                merged_model = self.base_model
                merged_model.save_pretrained(save_path)
                self.tokenizer.save_pretrained(save_path)
                add_vector_to_model_inplace(-merged_tv, self.base_model)
                del merged_tv
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
