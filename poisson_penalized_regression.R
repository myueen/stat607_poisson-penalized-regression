# Poisson Penalized Regression with Elastic Net Penalty (Coordinate Descent) ----
poisson_elastic_net <- function(X, Y, alpha1, alpha2, eps = 1e-6,
                                max_iter = 1000, interval = c(-20, 20)) {

  # Input validation ----
  # Check dimensions, non-negative integer counts Y, non-negative penalties, and positive eps
  X <- as.matrix(X)
  Y <- as.numeric(Y)
  n <- nrow(X)
  p <- ncol(X)

  if (length(Y) != n) stop("Length of Y must match the number of rows in X.")
  if (any(Y < 0 | Y != floor(Y))) stop("Y must contain non-negative integer counts.")
  if (alpha1 < 0 || alpha2 < 0) stop("Penalty parameters alpha1 and alpha2 must be >= 0.")
  if (eps <= 0) stop("Convergence tolerance eps must be > 0.")

  # Step 1: Initialize beta of length p + 1 ----
  # Set intercept beta_0 to log(mean(Y)) (with fallback if mean(Y) is 0) and slopes beta_{1:p} to 0
  y_bar <- mean(Y)
  beta_0 <- if (y_bar > 0) log(y_bar) else -10
  beta_slopes <- rep(0, p)
  beta <- c(beta_0, beta_slopes) # index 1 is beta_0; indices 2:(p+1) are beta_{1:p}

  # Step 2: Standardize X ----
  # Center and scale columns of X; handle zero-variance columns cleanly
  X_scaled <- scale(X)
  zero_var_cols <- attr(X_scaled, "scaled:scale") == 0
  if (any(zero_var_cols)) {
    X_scaled[, zero_var_cols] <- 0
  }
  X <- as.matrix(X_scaled)

  # Step 3: Define the objective function f(beta) ----
  # f(beta) = 1^T exp(beta_0 + X %*% beta_{1:p}) - Y^T (beta_0 + X %*% beta_{1:p})
  #           + alpha1 * ||beta_{1:p}||_1 + alpha2 * ||beta_{1:p}||_2^2
  objective_f <- function(b) {
    b0 <- b[1]
    b_slopes <- b[-1]

    eta <- b0 + as.vector(X %*% b_slopes)
    neg_log_lik <- sum(exp(eta)) - sum(Y * eta)
    l1_penalty  <- alpha1 * sum(abs(b_slopes))
    l2_penalty  <- alpha2 * sum(b_slopes^2)

    return(neg_log_lik + l1_penalty + l2_penalty)
  }

  # Step 4: Initialize iteration counter and convergence history ----
  k <- 0
  f_prev <- objective_f(beta)

  history <- data.frame(
    iter = 0,
    obj = f_prev,
    obj_diff = NA_real_,
    beta_max_diff = NA_real_,
    active_vars = 0
  )

  # Step 5: Coordinate descent loop ----
  # Repeat until |f(beta^k) - f(beta^{k-1})| < eps or max_iter is reached
  repeat {
    k <- k + 1
    beta_prev <- beta

    # Closed-form update for unpenalized intercept beta_0
    sum_Y <- sum(Y)
    if (sum_Y > 0) {
      beta[1] <- log(sum_Y / sum(exp(as.vector(X %*% beta[-1]))))
    } else {
      beta[1] <- -10
    }

    # Update each slope coordinate beta_j sequentially using latest values
    for (j in seq_len(p)) {
      coord_idx <- j + 1

      coord_obj <- function(b_j) {
        b_temp <- beta
        b_temp[coord_idx] <- b_j
        objective_f(b_temp)
      }

      # Minimize 1D objective over the specified interval
      opt <- optimize(coord_obj, interval = interval)

      # Snap tiny values to 0 to enforce L1 sparsity
      beta[coord_idx] <- ifelse(abs(opt$minimum) < 1e-8, 0, opt$minimum)
    }

    # Record convergence metrics for sweep k
    f_curr <- objective_f(beta)
    obj_diff <- abs(f_curr - f_prev)
    beta_max_diff <- max(abs(beta - beta_prev))

    history <- rbind(history, data.frame(
      iter = k,
      obj = f_curr,
      obj_diff = obj_diff,
      beta_max_diff = beta_max_diff,
      active_vars = sum(beta[-1] != 0)
    ))

    if (obj_diff < eps || k >= max_iter) {
      break
    }
    f_prev <- f_curr
  }

  # Step 6: Check KKT optimality conditions at final beta ----
  eta_hat <- beta[1] + as.vector(X %*% beta[-1])
  mu_hat <- exp(eta_hat)
  resid <- mu_hat - Y

  grad_b0 <- sum(resid)
  smooth_grad <- as.vector(t(X) %*% resid) + 2 * alpha2 * beta[-1]

  kkt_violation <- numeric(p)
  for (j in seq_len(p)) {
    if (beta[j + 1] != 0) {
      kkt_violation[j] <- abs(smooth_grad[j] + alpha1 * sign(beta[j + 1]))
    } else {
      kkt_violation[j] <- max(0, abs(smooth_grad[j]) - alpha1)
    }
  }

  # Step 7: Return estimated parameters and convergence diagnostics ----
  names(beta) <- c("(Intercept)", paste0("beta_", seq_len(p)))

  return(list(
    beta = beta,
    beta_0 = beta[1],
    beta_slopes = beta[-1],
    objective_value = f_curr,
    iterations = k,
    converged = (obj_diff < eps),
    monotone_decreasing = all(diff(history$obj) <= 1e-12),
    max_intercept_grad = abs(grad_b0),
    max_kkt_violation = max(kkt_violation),
    kkt_by_coord = kkt_violation,
    history = history
  ))
}
