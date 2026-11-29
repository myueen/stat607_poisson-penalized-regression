source("poisson_penalized_regression.R")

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


# Grid Search & K-Fold CV Function (supports optional patient grouping) ----
cv_poisson_elastic_net <- function(X, Y, alpha1_grid, alpha2_grid, K = 5,
                                   groups = NULL, eps = 1e-6, max_iter = 1000, seed = 42) {
  set.seed(seed)
  n <- nrow(X)

  # Group folds by patient ID if provided; otherwise split rows randomly
  if (is.null(groups)) {
    folds <- sample(rep(seq_len(K), length.out = n))
  } else {
    if (length(groups) != n) stop("Length of 'groups' must match nrow(X).")
    unique_groups <- unique(groups)
    group_folds <- sample(rep(seq_len(K), length.out = length(unique_groups)))
    folds <- group_folds[match(groups, unique_groups)]
  }

  grid <- expand.grid(alpha1 = alpha1_grid, alpha2 = alpha2_grid)
  grid$mean_val_loss <- NA_real_
  grid$sd_val_loss   <- NA_real_
  grid$n_nonzero     <- NA_integer_

  for (g in seq_len(nrow(grid))) {
    a1 <- grid$alpha1[g]
    a2 <- grid$alpha2[g]
    fold_losses <- numeric(K)

    for (k in seq_len(K)) {
      val_idx <- which(folds == k)
      tr_idx  <- which(folds != k)

      fit_k <- poisson_elastic_net(
        X = X[tr_idx, , drop = FALSE],
        Y = Y[tr_idx],
        alpha1 = a1,
        alpha2 = a2,
        eps = eps,
        max_iter = max_iter
      )

      fold_losses[k] <- poisson_val_loss(
        fit = fit_k,
        X_train = X[tr_idx, , drop = FALSE],
        X_val = X[val_idx, , drop = FALSE],
        Y_val = Y[val_idx]
      )
    }

    full_fit <- poisson_elastic_net(
      X = X, Y = Y, alpha1 = a1, alpha2 = a2, eps = eps, max_iter = max_iter
    )

    grid$mean_val_loss[g] <- mean(fold_losses)
    grid$sd_val_loss[g]   <- sd(fold_losses) / sqrt(K)
    grid$n_nonzero[g]     <- sum(full_fit$beta_slopes != 0)
  }

  best_idx <- which.min(grid$mean_val_loss)
  best_params <- grid[best_idx, ]

  best_fit <- poisson_elastic_net(
    X = X, Y = Y,
    alpha1 = best_params$alpha1,
    alpha2 = best_params$alpha2,
    eps = eps,
    max_iter = max_iter
  )

  list(
    grid_results = grid[order(grid$mean_val_loss), ],
    best_params = best_params,
    best_fit = best_fit
  )
}

