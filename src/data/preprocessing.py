import torch


def signed_log10(x, eps=1):
    return torch.sign(x) * torch.log10(1.0 + torch.abs(x) / eps)


def make_temp_mask(tempaxis, temp_min=None, temp_max=None):
    """
    Build boolean mask for temperature window.

    tempaxis: torch.Tensor or np.ndarray with shape (n_temp,)
    """
    if not torch.is_tensor(tempaxis):
        tempaxis = torch.tensor(tempaxis)

    mask = torch.ones_like(tempaxis, dtype=torch.bool)

    if temp_min is not None:
        mask &= tempaxis >= float(temp_min)

    if temp_max is not None:
        mask &= tempaxis <= float(temp_max)

    if mask.sum() == 0:
        raise ValueError(
            f"No temperature points left for temp_min={temp_min}, temp_max={temp_max}. "
            f"Available range: {tempaxis.min().item()} to {tempaxis.max().item()} K."
        )

    return mask

def build_curve_tensor(
    dataset,
    curve_names,
    log=False,
    flatten=True,
    add_first_derivative=False,
    add_second_derivative=False,
    temp_min = None,
    temp_max = None,
):
    """
    Build X or Y tensor from selected transport curves.

    Derivatives are computed per curve, never across curve boundaries.

    Returns:
        flatten=True:  shape (N, features)
        flatten=False: shape (N, channels, length)
    """
    curves = dataset.get_curves().clone()

    
    if temp_min is not None or temp_max is not None:
        tempaxis = dataset.get_tempaxis()
        temp_mask = make_temp_mask(tempaxis, temp_min=temp_min, temp_max=temp_max)
    
        print(
            f"Applying temperature mask: "
            f"{tempaxis[temp_mask][0]:.3f} K to {tempaxis[temp_mask][-1]:.3f} K "
            f"({temp_mask.sum().item()} / {len(tempaxis)} points)"
        )

        curves = curves[:, :, temp_mask]

    curve_idx = [dataset.curve_names.index(name) for name in curve_names]
    X = curves[:, curve_idx, :]            # (N, C, 100)

    if log:
        X = signed_log10(X)

    parts = [X]

    if add_first_derivative or add_second_derivative:
        d1 = torch.diff(X, dim=2)          # (N, C, 99)

        if add_first_derivative:
            parts.append(d1)

        if add_second_derivative:
            d2 = torch.diff(d1, dim=2)     # (N, C, 98)
            parts.append(d2)

    if flatten:
        parts = [p.reshape(p.shape[0], -1) for p in parts]
        X = torch.cat(parts, dim=1)
    else:
        # Only possible if all parts have the same length, which derivatives do not.
        # So keep this strict to avoid silent shape bugs.
        if len(parts) > 1:
            raise ValueError(
                "flatten=False with derivative features is ambiguous because "
                "raw curves, first derivatives, and second derivatives have different lengths."
            )
        X = parts[0]

    return X
    


def build_parameter_tensor(dataset, param_names, log_params=()):
    """
    Build tensor from selected physical parameters.
    """
    params = dataset.get_parameters().clone()  # (N, 7)

    param_idx = [dataset.param_names.index(name) for name in param_names]
    out = params[:, param_idx]

    for name in log_params:
        if name in param_names:
            local_idx = param_names.index(name)
            out[:, local_idx] = torch.log10(out[:, local_idx])

    return out


def build_classification_tensor(dataset, param="accdon", map_pm1_to_01=True):
    """
    Build classification target from a parameter, usually accdon.

    For accdon:
        -1 -> 0
        +1 -> 1
    """
    params = dataset.get_parameters().clone()

    idx = dataset.param_names.index(param)
    y = params[:, idx]

    if map_pm1_to_01:
        y = ((y + 1) / 2).long()
    else:
        y = y.long()

    return y


def build_conditional_parameter_tensor(
    dataset,
    param_names,
    log_params=(),
    class_param="accdon",
):
    """Build ``[class_01, regression parameters...]`` joint targets."""
    class_target = build_classification_tensor(
        dataset, param=class_param, map_pm1_to_01=True,
    ).to(dtype=torch.float32)
    parameter_target = build_parameter_tensor(
        dataset, param_names=param_names, log_params=log_params,
    )
    return torch.cat([class_target[:, None], parameter_target], dim=1)


def build_tensor_from_spec(dataset, spec):
    """
    Build a tensor according to a config/spec dictionary.

    Examples
    --------
    Curve spec:
        {
            "type": "curves",
            "curves": ["L12B"],
            "log": True,
            "flatten": True
        }

    Parameter spec:
        {
            "type": "parameters",
            "params": ["t", "alpha", "delta"],
            "log_params": ["gamma", "eweight"]
        }

    Classification spec:
        {
            "type": "classification",
            "param": "accdon",
            "map_pm1_to_01": True
        }

    Conditional classification/regression spec:
        {
            "type": "conditional_parameters",
            "class_param": "accdon",
            "params": ["t", "alpha", "delta", "gamma", "eposs", "eweight"],
            "log_params": ["gamma", "eweight"]
        }
    """
    spec_type = spec["type"]

    if spec_type == "curves":
        return build_curve_tensor(
            dataset,
            curve_names=spec["curves"],
            log=spec.get("log", False),
            flatten=spec.get("flatten", True),
            add_first_derivative=spec.get("add_first_derivative", False),
            add_second_derivative=spec.get("add_second_derivative", False),
            temp_min = spec.get("temp_min", None),
            temp_max = spec.get("temp_max", None)
        )

    if spec_type == "parameters":
        return build_parameter_tensor(
            dataset,
            param_names=spec["params"],
            log_params=spec.get("log_params", ()),
        )

    if spec_type == "classification":
        return build_classification_tensor(
            dataset,
            param=spec.get("param", "accdon"),
            map_pm1_to_01=spec.get("map_pm1_to_01", True),
        )

    if spec_type == "conditional_parameters":
        return build_conditional_parameter_tensor(
            dataset,
            param_names=spec["params"],
            log_params=spec.get("log_params", ()),
            class_param=spec.get("class_param", "accdon"),
        )

    raise ValueError(f"Unknown spec type: {spec_type}")


def apply_filters(dataset, X, Y, filters=None):
    """
    Filter X and Y based on raw dataset parameters.

    Example:
        filters = {"accdon": 1.0}
        filters = {"accdon": -1.0, "eweight": -2.0}
    """
    if not filters:
        return X, Y

    params = dataset.get_parameters()
    mask = torch.ones(len(params), dtype=torch.bool)

    for name, value in filters.items():
        idx = dataset.param_names.index(name)
        mask &= params[:, idx] == value

    return X[mask], Y[mask]


def add_derivative_features(X, first=False, second=False):
    """
    Add first/second finite-difference features.

    Expects flattened input of shape (N, features).
    """
    parts = [X]

    if first or second:
        d1 = torch.diff(X, dim=1)

        if first:
            parts.append(d1)

        if second:
            d2 = torch.diff(d1, dim=1)
            parts.append(d2)

    return torch.cat(parts, dim=1)


def build_xy_from_specs(dataset, input_spec, target_spec, filters=None):
    """
    Main high-level helper.

    Builds arbitrary X/Y pairs from raw TransportDataset.

    Examples:
        L12B -> parameters
        L12B -> accdon
        L11  -> L12
        all curves -> parameters
    """
    X = build_tensor_from_spec(dataset, input_spec)
    Y = build_tensor_from_spec(dataset, target_spec)

    X, Y = apply_filters(dataset, X, Y, filters=filters)
    return X, Y




def sample_curve_with_temperature(
    X,
    tempaxis,
    n_points,
    seed=42,
    flatten_output=True,
):
    """
    Randomly sample temperature points and append the normalized log-temperature.

    Parameters
    ----------
    X:
        Tensor of shape (N, T), containing one transport curve.
    tempaxis:
        Tensor or array of shape (T,).
    n_points:
        Number of temperature points to sample.
    seed:
        Random seed for reproducible sampling.

    Returns
    -------
    Tensor of shape (N, 2 * n_points), flattened for an MLP.
    """
    if X.ndim != 2:
        raise ValueError(
            f"Expected X with shape (N, T), got {tuple(X.shape)}"
        )

    N, T = X.shape
    B = min(n_points, T)

    temp = torch.as_tensor(
        tempaxis,
        dtype=X.dtype,
        device=X.device,
    )

    temp = torch.log10(temp)
    temp = (temp - temp.mean()) / temp.std()

    generator = torch.Generator(device=X.device)
    generator.manual_seed(seed)

    random_values = torch.rand(
        N,
        T,
        generator=generator,
        device=X.device,
    )

    indices = random_values.argsort(dim=1)[:, :B]
    indices = indices.sort(dim=1).values

    sampled_curve = torch.gather(X, dim=1, index=indices)

    sampled_temp = temp.unsqueeze(0).expand(N, -1)
    sampled_temp = torch.gather(
        sampled_temp,
        dim=1,
        index=indices,
    )

    curve_tensor = torch.stack(
        [sampled_curve, sampled_temp],
        dim=2,
    )  # (N, B, 2)
    if flatten_output:
        return curve_tensor.reshape(N, -1)
    return curve_tensor