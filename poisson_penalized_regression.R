# Poisson Penalized Regression with Elastic Net Penalty (Coordinate Descent) ----
poisson_elastic_net <- function(X, Y, alpha1, alpha2, eps = 1e-6,
                                max_iter = 1000, interval = c(-20, 20)) {

  # Input validation ----
  # Require: Response data Y in ({0} U Z^+)^n, X in R^(n x p), alpha1 >= 0, alpha2 >= 0, eps > 0
  X <- as.matrix(X)
  Y <- as.numeric(Y)
  n <- nrow(X)
  p <- ncol(X)

  if (length(Y) != n) stop("Length of Y must match the number of rows in X.")
  if (any(Y < 0 | Y != floor(Y))) stop("Y must contain non-negative integer counts.")
  if (alpha1 < 0 || alpha2 < 0) stop("Penalty parameters alpha1 and alpha2 must be >= 0.")
  if (eps <= 0) stop("Convergence tolerance eps must be > 0.")

  # Step 1: Initialize beta of length p + 1 ----
  # beta_0 <- log(mean(Y)), beta_j <- 0 for j = 1, ..., p
  # (Guard against mean(Y) == 0 so log(mean(Y)) does not become -Inf)
  y_bar <- mean(Y)
  beta_0 <- if (y_bar > 0) log(y_bar) else -10
  beta_slopes <- rep(0, p)
  beta <- c(beta_0, beta_slopes) # length p + 1: index 1 is beta_0, indices 2:(p+1) are beta_{1:p}

  # Step 2: Standardize X ----
  # X <- Standardized X (column-wise centering and scaling)
  X_scaled <- scale(X)
  zero_var_cols <- attr(X_scaled, "scaled:scale") == 0
  if (any(zero_var_cols)) {
    X_scaled[, zero_var_cols] <- 0
  }
  X <- as.matrix(X_scaled)

  # Step 3: Define the objective function f(beta) ----
  # f(beta) <- 1^T exp(beta_0 + X %*% beta_{1:p}) - Y^T (beta_0 + X %*% beta_{1:p})
  #            + alpha1 * ||beta_{1:p}||_1 + alpha2 * ||beta_{1:p}||_2^2
  objective_f <- function(b) {
    b0 <- b[1]
    b_slopes <- b[-1]

    eta <- b0 + as.vector(X %*% b_slopes)
    neg_log_lik <- sum(exp(eta)) - sum(Y * eta)
    l1_penalty  <- alpha1 * sum(abs(b_slopes))
    l2_penalty  <- alpha2 * sum(b_slopes^2)

    return(neg_log_lik + l1_penalty + l2_penalty)
  }

  # Step 4: Initialize iteration counter and previous objective ----
  # k <- 0
  k <- 0
  f_prev <- objective_f(beta)

  # Step 5: Coordinate Descent Loop ----
  # repeat ... until |f(beta^k) - f(beta^{k-1})| < eps
  repeat {
    k <- k + 1

    # Update beta_0^k in arg min_{beta_0} f(beta_0, beta_1^{k-1}, ..., beta_p^{k-1})
    # Note: Closed-form update exists for unpenalized intercept beta_0!
    # Setting d/d(beta_0) [sum(exp(beta_0 + X %*% beta_{1:p})) - sum(Y * (beta_0 + X %*% beta_{1:p}))] = 0
    # gives: exp(beta_0) * sum(exp(X %*% beta_{1:p})) = sum(Y)
    sum_Y <- sum(Y)
    if (sum_Y > 0) {
      beta[1] <- log(sum_Y / sum(exp(as.vector(X %*% beta[-1]))))
    } else {
      beta[1] <- -10
    }

    # Update beta_j^k for j = 1, ..., p sequentially using most recent coordinates
    for (j in seq_len(p)) {
      coord_idx <- j + 1 # offset by 1 because beta[1] is beta_0

      coord_obj <- function(b_j) {
        b_temp <- beta
        b_temp[coord_idx] <- b_j
        objective_f(b_temp)
      }

      # 1D minimization using Brent's method (handles L1 kink at 0)
      opt <- optimize(coord_obj, interval = interval)

      # Snap near-zero estimates to exact 0 for L1 sparsity
      beta[coord_idx] <- ifelse(abs(opt$minimum) < 1e-8, 0, opt$minimum)
    }

    # Evaluate updated objective and check stopping criterion: |f(beta^k) - f(beta^{k-1})| < eps
    f_curr <- objective_f(beta)
    if (abs(f_curr - f_prev) < eps || k >= max_iter) {
      break
    }
    f_prev <- f_curr
  }

  # Step 6: Return beta that minimized f ----
  names(beta) <- c("(Intercept)", paste0("beta_", seq_len(p)))
  return(list(
    beta = beta,
    beta_0 = beta[1],
    beta_slopes = beta[-1],
    objective_value = f_curr,
    iterations = k,
    converged = (abs(f_curr - f_prev) < eps)
  ))
}








