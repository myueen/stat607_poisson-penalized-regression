# Load the Poisson Elastic Net coordinate descent solver
source("poisson_penalized_regression.R")

# K-Fold Cross-Validation & Grid Search for (alpha1, alpha2) ----

# Compute out-of-sample Poisson negative log-likelihood on validation data
poisson_val_loss <- function(fit, X_train, X_val, Y_val) {
  # Fit scale() on X_train only so validation scaling uses training statistics
  X_tr_scaled <- scale(X_train)
  tr_center <- attr(X_tr_scaled, "scaled:center")
  tr_scale  <- attr(X_tr_scaled, "scaled:scale")

  # Center X_val using training column means
  X_val_scaled <- sweep(X_val, 2, tr_center, "-")

  # Flag columns that are constant within the training fold
  zero_var <- (tr_scale == 0)

  # Scale varying predictors using training standard deviations
  if (any(!zero_var)) {
    X_val_scaled[, !zero_var] <- sweep(X_val_scaled[, !zero_var, drop = FALSE], 2, tr_scale[!zero_var], "/")
  }

  # Zero out constant columns to match how training handles zero variance
  if (any(zero_var)) {
    X_val_scaled[, zero_var] <- 0
  }

  # Evaluate linear predictor and expected count mu = exp(eta) on validation rows
  eta_val <- fit$beta_0 + as.vector(X_val_scaled %*% fit$beta_slopes)
  mu_val  <- exp(eta_val)

  # Mean unnormalized Poisson negative log-likelihood (dropping log(Y!) constant)
  mean(mu_val - Y_val * eta_val)
}


# Grid Search & K-Fold CV Function (supports optional patient grouping) ----
cv_poisson_elastic_net <- function(X, Y, alpha1_grid, alpha2_grid, K = 5,
                                   groups = NULL, eps = 1e-6, max_iter = 1000, seed = 42) {
  set.seed(seed)
  n <- nrow(X)

  # Assign folds by group (e.g., patient ID) if provided, otherwise by individual row
  if (is.null(groups)) {
    folds <- sample(rep(seq_len(K), length.out = n))
  } else {
    if (length(groups) != n) stop("Length of 'groups' must match nrow(X).")
    unique_groups <- unique(groups)
    group_folds <- sample(rep(seq_len(K), length.out = length(unique_groups)))
    folds <- group_folds[match(groups, unique_groups)]
  }

  # Create tuning grid and preallocate summary columns
  grid <- expand.grid(alpha1 = alpha1_grid, alpha2 = alpha2_grid)
  grid$mean_val_loss <- NA_real_
  grid$sd_val_loss   <- NA_real_
  grid$n_nonzero     <- NA_integer_

  # Evaluate each (alpha1, alpha2) pair across K folds
  for (g in seq_len(nrow(grid))) {
    a1 <- grid$alpha1[g]
    a2 <- grid$alpha2[g]
    fold_losses <- numeric(K)

    for (k in seq_len(K)) {
      val_idx <- which(folds == k)
      tr_idx  <- which(folds != k)

      # Fit model on training fold
      fit_k <- poisson_elastic_net(
        X = X[tr_idx, , drop = FALSE],
        Y = Y[tr_idx],
        alpha1 = a1,
        alpha2 = a2,
        eps = eps,
        max_iter = max_iter
      )

      # Score model on held-out validation fold
      fold_losses[k] <- poisson_val_loss(
        fit = fit_k,
        X_train = X[tr_idx, , drop = FALSE],
        X_val = X[val_idx, , drop = FALSE],
        Y_val = Y[val_idx]
      )
    }

    # Fit on all data once to count active (non-zero) slope predictors at this penalty pair
    full_fit <- poisson_elastic_net(
      X = X, Y = Y, alpha1 = a1, alpha2 = a2, eps = eps, max_iter = max_iter
    )

    # Store mean CV loss, standard error across folds, and non-zero slope count
    grid$mean_val_loss[g] <- mean(fold_losses)
    grid$sd_val_loss[g]   <- sd(fold_losses) / sqrt(K)
    grid$n_nonzero[g]     <- sum(full_fit$beta_slopes != 0)
  }

  # Select penalty pair with lowest mean validation loss
  best_idx <- which.min(grid$mean_val_loss)
  best_params <- grid[best_idx, ]

  # Refit final model on the full dataset using the best hyperparameters
  best_fit <- poisson_elastic_net(
    X = X, Y = Y,
    alpha1 = best_params$alpha1,
    alpha2 = best_params$alpha2,
    eps = eps,
    max_iter = max_iter
  )

  # Return sorted grid results, best tuning parameters, and final full-data fit
  list(
    grid_results = grid[order(grid$mean_val_loss), ],
    best_params = best_params,
    best_fit = best_fit
  )
}
