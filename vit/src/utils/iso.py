import torch
import math


def _add_diagonal_jitter(matrix, eps):
    if eps <= 0:
        return matrix
    jittered = matrix.clone()
    min_dim = min(jittered.shape[-2], jittered.shape[-1])
    idx = torch.arange(min_dim, device=jittered.device)
    jittered[idx, idx] += eps
    return jittered


def _robust_svd(matrix, label="", jitter_eps=1e-8):
    original_device = matrix.device
    original_dtype = matrix.dtype

    attempts = [
        ("native", original_device, original_dtype, 0.0),
    ]
    if original_dtype != torch.float64:
        attempts.append(("native_fp64", original_device, torch.float64, 0.0))
    attempts.extend(
        [
            ("cpu_fp64", "cpu", torch.float64, 0.0),
            ("cpu_fp64_jitter", "cpu", torch.float64, jitter_eps),
        ]
    )

    last_exc = None
    for attempt_name, device, dtype, eps in attempts:
        try:
            work = matrix.to(device=device, dtype=dtype)
            work = _add_diagonal_jitter(work, eps)
            u, s, v = torch.linalg.svd(work, full_matrices=False)
            return (
                u.to(device=original_device, dtype=original_dtype),
                s.to(device=original_device, dtype=original_dtype),
                v.to(device=original_device, dtype=original_dtype),
            )
        except RuntimeError as exc:
            last_exc = exc
            if label:
                print(f"[SVD Fallback] {label} failed on {attempt_name}: {exc}")

    raise RuntimeError(f"SVD failed for {label or 'unnamed matrix'}") from last_exc


def _orthogonalize_via_polar(matrix, label="", row_orthonormal=False):
    try:
        u, _, v = _robust_svd(matrix, label=label)
        return u @ v
    except RuntimeError as exc:
        print(f"[QR Fallback] {label or 'unnamed matrix'}: {exc}")
        work = matrix.to(device="cpu", dtype=torch.float64)
        if row_orthonormal:
            q, _ = torch.linalg.qr(work.T, mode="reduced")
            ortho = q.T
        else:
            q, _ = torch.linalg.qr(work, mode="reduced")
            ortho = q
        return ortho.to(device=matrix.device, dtype=matrix.dtype)


def iso_c(task_vectors, config):
    device = config.device
    print("Computing SVD...")
    with torch.no_grad():
        new_vector = {}
        for key in task_vectors[0].vector:
            tvs = [task_vector.vector[key].to(device) for task_vector in task_vectors]
            new_vector[key] = sum(tvs) / len(tvs)

            if len(task_vectors[0].vector[key].shape) == 2 and "text_projection" not in key:
                new_vector[key] *= len(tvs)
                U, S, V = _robust_svd(new_vector[key], label=key)
                S_mean = torch.ones_like(S) * S.mean()

                new_vector[key] = torch.linalg.multi_dot(
                    (
                        U,
                        torch.diag(S_mean),
                        V,
                    )
                )

    return new_vector


@torch.no_grad()
def iso_cts(task_vectors, config):
    device = config.device
    new_vector = {}

    print("Computing SVD...")
    for key in task_vectors[0].vector:
        shape_ = task_vectors[0].vector[key].shape

        is_2d_matrix = (len(shape_) == 2) and ("text_projection" not in key)
        if not is_2d_matrix:
            print(f"Combining by avg {key}...")
            for i, (task_vector, dataset) in enumerate(zip(task_vectors, config.DATASETS)):
                vec = task_vector.vector[key].to(device)
                if i == 0:
                    new_vector[key] = vec.clone()
                else:
                    new_vector[key] += (vec - new_vector[key]) / (i + 1)
            continue
        
        print(f"Computing common space using sum for {key}...")
        combined_w = sum([task_vector.vector[key].to(device) for task_vector in task_vectors])

        ### Calculate the common space size (making sure that task specific space is equally divisible) ###
        common_space_index_s = int(min(shape_) * config.method.common_space_fraction)
        _task_specific_total_space_index_s = round((min(shape_) - common_space_index_s) / len(config.DATASETS)) * len(config.DATASETS)
        common_space_index_s = min(shape_) - _task_specific_total_space_index_s

        u, s, v = _robust_svd(combined_w, label=f"{key}:common")
        common_space_u = u[:, :common_space_index_s]
        common_space_s = s[:common_space_index_s]
        common_space_v = v[:common_space_index_s, :]
        ###################################################################
        
        ### Calculate task specific space ###
        n_dims_per_task = int((min(shape_) - common_space_index_s) / len(config.DATASETS))
        for i, task_vector in enumerate(task_vectors):
            w = task_vector.vector[key].to(device)

            # calculate the projection onto task specific space to remove the common space
            w_ts = w - common_space_u @ common_space_u.T @ w
            u_ts, s_ts, v_ts = _robust_svd(w_ts, label=f"{key}:task_specific:{i}")
            
            if i == 0:
                combined_space_u = torch.zeros_like(u_ts, device=device)
                combined_space_s = torch.zeros_like(s_ts, device=device)
                combined_space_v = torch.zeros_like(v_ts, device=device)
                
            combined_space_u[:, i * n_dims_per_task : (i + 1) * n_dims_per_task] = u_ts[:, :n_dims_per_task]
            combined_space_s[i * n_dims_per_task : (i + 1) * n_dims_per_task] = s_ts[:n_dims_per_task]
            combined_space_v[i * n_dims_per_task : (i + 1) * n_dims_per_task, :] = v_ts[:n_dims_per_task, :]
        ###################################################################
        
        combined_space_u[:, len(config.DATASETS) * n_dims_per_task : len(config.DATASETS) * n_dims_per_task + common_space_index_s] = common_space_u
        combined_space_s[len(config.DATASETS) * n_dims_per_task : len(config.DATASETS) * n_dims_per_task + common_space_index_s] = common_space_s
        combined_space_v[len(config.DATASETS) * n_dims_per_task : len(config.DATASETS) * n_dims_per_task + common_space_index_s, :] = common_space_v
        
        ### Orthogonalize combined_space_u and combined_space_v ###
        combined_space_u = _orthogonalize_via_polar(combined_space_u, label=f"{key}:combined_u")
        combined_space_v = _orthogonalize_via_polar(
            combined_space_v,
            label=f"{key}:combined_v",
            row_orthonormal=True,
        )
        ###################################################################
        
        combined_space_s = torch.ones_like(combined_space_s) * combined_space_s.mean()
                
        new_vector[key] = torch.linalg.multi_dot(
            (
                combined_space_u,
                torch.diag(combined_space_s),
                combined_space_v,
            )
        )
    
    return new_vector
