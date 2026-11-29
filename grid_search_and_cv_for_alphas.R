# K-Fold Cross-Validation & Grid Search for (alpha1, alpha2) ----

# Helper: Compute out-of-sample Poisson negative log-likelihood on validation data
poisson_val_loss <- function(fit, X_train, X_val, Y_val) {
  # Replicate the exact training standardization used inside poisson_elastic_net()
  # Extract column means and standard deviations strictly from X_train to prevent data leakage
  X_tr_scaled <- scale(X_train)
  tr_center <- attr(X_tr_scaled, "scaled:center")
  tr_scale  <- attr(X_tr_scaled, "scaled:scale")

  # Center validation predictors using training column means
  X_val_scaled <- sweep(X_val, 2, tr_center, "-")

  # Identify constant (zero-variance) columns in the training fold
  zero_var <- (tr_scale == 0)

  # Scale non-constant validation columns by training standard deviations
  if (any(!zero_var)) {
    X_val_scaled[, !zero_var] <- sweep(X_val_scaled[, !zero_var, drop = FALSE], 2, tr_scale[!zero_var], "/")
  }

  # Set zero-variance columns to 0 to match training behavior
  if (any(zero_var)) {
    X_val_scaled[, zero_var] <- 0
  }

  # Compute linear predictor (eta) and predicted Poisson rate (mu = exp(eta)) on validation fold
  eta_val <- fit$beta_0 + as.vector(X_val_scaled %*% fit$beta_slopes)
  mu_val  <- exp(eta_val)

  # Return mean Poisson negative log-likelihood across validation observations (ignoring constant log(Y!))
  mean(mu_val - Y_val * eta_val)
}

# Grid Search Function ----
# Evaluates all combinations of L1 (alpha1) and L2 (alpha2) penalties via K-fold cross-validation
cv_poisson_elastic_net <- function(X, Y, alpha1_grid, alpha2_grid, K = 5,
                                   eps = 1e-6, max_iter = 1000, seed = 42) {
  # Set random seed for reproducible fold assignments
  set.seed(seed)
  n <- nrow(X)

  # Randomly assign each observation to one of K roughly equal folds
  folds <- sample(rep(seq_len(K), length.out = n))

  # Create a data frame containing all (alpha1, alpha2) pairs and initialize metric columns
  grid <- expand.grid(alpha1 = alpha1_grid, alpha2 = alpha2_grid)
  grid$mean_val_loss <- NA_real_  # Average validation loss across the K folds
  grid$sd_val_loss   <- NA_real_  # Standard error of validation loss across the K folds
  grid$n_nonzero     <- NA_integer_ # Count of non-zero slope coefficients on the full dataset

  # Loop over every hyperparameter combination in the grid
  for (g in seq_len(nrow(grid))) {
    a1 <- grid$alpha1[g]
    a2 <- grid$alpha2[g]
    fold_losses <- numeric(K) # Vector to store validation loss for each of the K folds

    # Perform K-fold cross-validation for the current (alpha1, alpha2) pair
    for (k in seq_len(K)) {
      # Partition indices into validation fold k and training folds (all other folds)
      val_idx <- which(folds == k)
      tr_idx  <- which(folds != k)

      # Fit the Poisson Elastic Net model on the K - 1 training folds
      fit_k <- poisson_elastic_net(
        X = X[tr_idx, , drop = FALSE],
        Y = Y[tr_idx],
        alpha1 = a1,
        alpha2 = a2,
        eps = eps,
        max_iter = max_iter
      )

      # Evaluate out-of-sample negative log-likelihood on the held-out validation fold k
      fold_losses[k] <- poisson_val_loss(
        fit = fit_k,
        X_train = X[tr_idx, , drop = FALSE],
        X_val = X[val_idx, , drop = FALSE],
        Y_val = Y[val_idx]
      )
    }

    # Fit on the full dataset to inspect feature sparsity at this (alpha1, alpha2) pair
    full_fit <- poisson_elastic_net(X = X, Y = Y, alpha1 = a1, alpha2 = a2,
                                    eps = eps, max_iter = max_iter)

    # Record summary CV metrics and model sparsity for grid row g
    grid$mean_val_loss[g] <- mean(fold_losses)
    grid$sd_val_loss[g]   <- sd(fold_losses) / sqrt(K) # Standard error across K folds
    grid$n_nonzero[g]     <- sum(full_fit$beta_slopes != 0)
  }

  # Identify the hyperparameter pair with the lowest mean validation loss
  best_idx <- which.min(grid$mean_val_loss)
  best_params <- grid[best_idx, ]

  # Refit the final model on the entire dataset using the optimal (alpha1, alpha2) values
  best_fit <- poisson_elastic_net(
    X = X, Y = Y,
    alpha1 = best_params$alpha1,
    alpha2 = best_params$alpha2,
    eps = eps,
    max_iter = max_iter
  )

  # Return sorted grid search table, optimal hyperparameters, and final refitted model
  list(
    grid_results = grid[order(grid$mean_val_loss), ],
    best_params = best_params,
    best_fit = best_fit
  )
}

