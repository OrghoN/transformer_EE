"""
define loss function
"""

import torch

# shape of output and target: (batch_size, output_dim)
# shape of weight: (batch_size, 1)

# for shifting
constant = 2.0

# base loss functions
def MSE_loss(output, target, weight=None):
    """
    mean squared error loss
    """
    # Note: torch.mean() returns the mean value of all elements in the input tensor, which is a scalar value.
    if weight is None:
        return torch.mean((output - target) ** 2)
    return torch.mean(weight * (output - target) ** 2)

def MACE_loss(output, target, weight=None):
    """
    mean absolute cubic error loss
    """
    # Note: torch.mean() returns the mean value of all elements in the input tensor, which is a scalar value.
    if weight is None:
        return torch.mean(torch.abs(output - target) ** 3)
    return torch.mean(weight * torch.abs(output - target) ** 3)


def MAE_loss(output, target, weight=None):
    """
    mean absolute error loss
    """
    if weight is None:
        return torch.mean(torch.abs(output - target))
    return torch.mean(weight * torch.abs(output - target))


def MAPE_loss(output, target, weight=None):
    """
    mean absolute percentage error loss, similar to L1 loss
    """
    if weight is None:
        return torch.mean(torch.abs(output - target) / (0.01 + torch.abs(target)))
    return torch.mean(weight * torch.abs(output - target) / (0.01 + torch.abs(target)))


##################################
# shifted loss functions
#################################

def MSE_loss_shifted(output, target, weight=None):
    """
    shifted mean squared error loss
    """
    # Note: torch.mean() returns the mean value of all elements in the input tensor, which is a scalar value.
    if weight is None:
        return torch.mean((( output + constant ) - ( target )) ** 2)
    return torch.mean(weight * (( output + constant ) - ( target )) ** 2)

def MACE_loss_shifted(output, target, weight=None):
    """
    shifted mean absolute cubic error loss
    """
    # Note: torch.mean() returns the mean value of all elements in the input tensor, which is a scalar value.
    if weight is None:
        return torch.mean(torch.abs(( output + constant ) - ( target )) ** 3)
    return torch.mean(weight * torch.abs(( output + constant ) - ( target )) ** 3)


def MAE_loss_shifted(output, target, weight=None):
    """
    shifted mean absolute error loss
    """
    if weight is None:
        return torch.mean(torch.abs(( output - constant ) - ( target )))
    return torch.mean(weight * torch.abs(( output - constant ) - ( target )))


def MAPE_loss_shifted(output, target, weight=None):
    """
    shifted mean absolute percentage error loss, similar to L1 loss
    """
    if weight is None:
        return torch.mean(torch.abs( ( output + constant) - ( target )) / (0.01 + torch.abs( target )))
    return torch.mean(weight * torch.abs( ( output + constant) - ( target )) / (0.01 + torch.abs( target )))


def masked_MAPE_loss(output, target, weight=None):
    """
    mean absolute percentage error loss that ignores entries with target <= 0
    (e.g. the trueLepE = -0.5 placeholder of background events without a primary electron).
    The mean is taken over the remaining entries only; if there are none, the loss is 0.
    Plain MAPE_loss is left unchanged so that other configs are not affected.
    """
    mask = target > 0
    # Use a safe denominator for masked entries so no inf/nan enters the graph.
    safe_target = torch.where(mask, target, torch.ones_like(target))
    term = torch.abs(output - target) / safe_target
    if weight is not None:
        term = weight * term
    term = torch.where(mask, term, torch.zeros_like(term))
    n = mask.sum()
    if n == 0:
        return term.sum() * 0.0
    return term.sum() / n


def _masked_log_residual(output, target):
    """(output - log(target)) and the mask target > 0. output is the predicted log-energy
    (config "target_transform": "log"). Masked entries use log(1) = 0 so no inf/nan enters the
    graph."""
    mask = target > 0
    safe_target = torch.where(mask, target, torch.ones_like(target))
    return output - torch.log(safe_target), mask


def _masked_mean(term, mask, weight):
    if weight is not None:
        term = weight * term
    term = torch.where(mask, term, torch.zeros_like(term))
    n = mask.sum()
    if n == 0:
        return term.sum() * 0.0
    return term.sum() / n


def masked_log_L1_loss(output, target, weight=None):
    """
    L1 loss in log-energy: |output - log(target)|, ignoring entries with target <= 0.
    output must be the predicted log-energy (use with "target_transform": {name: "log"}).
    The minimiser is the median of log(target), i.e. median(E_pred / E_true) = 1, whereas
    MAPE's minimiser is the 1/target-weighted median, which lies below the median wherever the
    resolution is wide. Same masking/normalisation convention as masked_MAPE_loss.
    """
    r, mask = _masked_log_residual(output, target)
    return _masked_mean(torch.abs(r), mask, weight)


LOG_HUBER_DELTA = 0.1  # in log-energy, i.e. about 10 %


def masked_log_huber_loss(output, target, weight=None):
    """
    Huber loss in log-energy (quadratic for |r| < LOG_HUBER_DELTA, linear beyond), ignoring
    entries with target <= 0. Fallback for masked_log_L1_loss if L1 trains slowly; note that
    its core targets the mean rather than the median of log(target).
    """
    r, mask = _masked_log_residual(output, target)
    a = torch.abs(r)
    d = LOG_HUBER_DELTA
    term = torch.where(a < d, 0.5 * a * a / d, a - 0.5 * d)
    return _masked_mean(term, mask, weight)


# add base loss functions to loss_function dictionary
loss_function = {
    "mean squared error": MSE_loss,
    "mean absolute error": MAE_loss,
    "mean absolute percentage error": MAPE_loss,
    "masked mean absolute percentage error": masked_MAPE_loss,
    "masked log absolute error": masked_log_L1_loss,
    "masked log huber": masked_log_huber_loss,
    "mean absolute cubic error": MACE_loss,
    "shifted mean squared error": MSE_loss_shifted,
    "shifted mean absolute error": MAE_loss_shifted,
    "shifted mean absolute percentage error": MAPE_loss_shifted,
    "shifted mean absolute cubic error": MACE_loss_shifted,
}


# set up a base loss function by name
def get_loss_function(loss_function_name, output, target, weight=None):
    """
    get loss function
    """
    return loss_function[loss_function_name](output, target, weight)


def weight_column(weight, i):
    """Per-event weight for target i. weight has shape (B, 1) (one weight per event, the
    default) or (B, n_targets) (config "weight_per_target": true). Returns shape (B,)."""
    if weight is None:
        return None
    if weight.dim() == 2 and weight.shape[1] > 1:
        return weight[:, i]
    return torch.squeeze(weight)


# complex loss functions utilize base loss functions


def linear_combination_loss(output, target, weight=None, **kwargs):
    """
    linear combination of base loss functions
    coefficients, base_loss_names should have the same length, which is the number of output variables
    e.g. kwargs = {"coefficients": [0.5, 0.5], "base_loss_names": ["mean squared error", "mean absolute error"]}
    """
    if "base_loss_names" not in kwargs or "coefficients" not in kwargs:
        raise ValueError("base_loss_names and coefficients must be provided in kwargs")

    if len(kwargs["base_loss_names"]) != len(kwargs["coefficients"]):
        raise ValueError(
            "base_loss_names and coefficients must have the same length\n",
            "len(base_loss_names):",
            len(kwargs["base_loss_names"]),
            "\nlen(coefficients):",
            len(kwargs["coefficients"]),
        )

    base_loss_names = kwargs["base_loss_names"]
    coefficients = kwargs["coefficients"]
    linear_loss = 0
    for i in range(len(base_loss_names)):
        linear_loss += coefficients[i] * loss_function[base_loss_names[i]](
            output[:, i], target[:, i], weight_column(weight, i)
        )
    return linear_loss

def abs_invariant_mass_squared_prediction_loss(output, weight=None):
    """
    A function to calculate the invariant mass prediction of the neutrino from the output.
    The function should be used in concert with the linear_combination_loss function
    as a source of "continuous pretraining" to seed the model outputs with a good starting point.
    Assumes the output is a 4-vector with the first element being the energy and the last three elements being the momentum
    """
    
    #abs_inv_mass_sq = 0 #initialize the loss to a nonphysical value--necessary?
    #Assumes an ordering to the output, which is: energy, px, py, pz
    #pred_energy = output[:, 0].item()
    
    # if weight is None:
    #     return torch.mean((output[:, 0]**2 - output[:, 1]**2 - output[:, 2]**2 - output[:, 3]**2))**2
    # return torch.mean(weight * (output[:, 0]**2 - output[:, 1]**2 - output[:, 2]**2 - output[:, 3]**2))**2
    if weight is None:
        return 125.0*torch.mean((output[:, 0]**2 - output[:, 1]**2 - output[:, 2]**2 - output[:, 3]**2))**2
    return 125.0*torch.mean(weight * (output[:, 0]**2 - output[:, 1]**2 - output[:, 2]**2 - output[:, 3]**2))**2

def abs_invariant_mass_squared_prediction_loss_shifted(output, weight=None):
    """
    A function to calculate the invariant mass prediction of the neutrino from the output.
    The function should be used in concert with the linear_combination_loss function
    as a source of "continuous pretraining" to seed the model outputs with a good starting point.
    Assumes the output is a 4-vector with the first element being the energy and the last three elements being the momentum
    """
    
    #abs_inv_mass_sq = 0 #initialize the loss to a nonphysical value--necessary?
    #Assumes an ordering to the output, which is: energy, px, py, pz
    #pred_energy = output[:, 0].item()
    
    if weight is None:
        return torch.mean(((output[:, 0] + constant)**2 - (output[:, 1] + constant)**2 - (output[:, 2] + constant)**2 - (output[:, 3] + constant)**2))**2
    return torch.mean(weight * ((output[:, 0] + constant)**2 - (output[:, 1] + constant)**2 - (output[:, 2] + constant)**2 - (output[:, 3] + constant)**2))**2
    #     return torch.mean(torch.abs(output - target))
    # return torch.mean(weight * torch.abs(output - target))
