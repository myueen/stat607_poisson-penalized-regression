# Poisson Penalized Regression with Elastic Net Penalty (Coordinate Descent) ----
poisson_elastic_net <- function(X, Y, alpha1, alpha2,
                                max_iter = 1000, tol = 1e-6,
                                interval = c(-20, 20)) {

  # Input validation ----
  # Require: Response data Y in R^n, Explanatory data X in R^(n x p), alpha1 > 0, alpha2 > 0
  X <- as.matrix(X)
  Y <- as.numeric(Y)
  n <- nrow(X)
  p <- ncol(X)

  if (length(Y) != n) stop("Length of Y must match the number of rows in X.")
  if (alpha1 <= 0 || alpha2 <= 0) stop("Penalty parameters alpha1 and alpha2 must be > 0.")

  # Step 1: Initialize beta as a vector of length p ----
  # Corresponds to: beta <- Initialize an array of length p
  beta <- rep(0, p)

  # Step 2: Standardize X ----
  # Corresponds to: X <- Standardized X (column-wise centering and scaling)
  # Note: If a column has zero variance, keep it as zeros to avoid NaNs
  X_scaled <- scale(X)
  zero_var_cols <- attr(X_scaled, "scaled:scale") == 0
  if (any(zero_var_cols)) {
    X_scaled[, zero_var_cols] <- 0
  }
  X <- as.matrix(X_scaled)

  # Step 3: Define the objective function f(beta) ----
  # Corresponds to: f(beta) <- { sum(exp(X %*% beta)) - Y^T (X %*% beta) + alpha1 * ||beta||_1 + alpha2 * ||beta||_2 }
  # Note: In vector notation, e^(X*beta) is summed over all n observations (1^T exp(X*beta))
  objective_f <- function(b) {
    eta <- as.vector(X %*% b)
    neg_log_lik <- sum(exp(eta)) - sum(Y * eta)
    l1_penalty  <- alpha1 * sum(abs(b))
    l2_penalty  <- alpha2 * sqrt(sum(b^2)) # Euclidean (L2) norm ||beta||_2 as written in algorithm
    return(neg_log_lik + l1_penalty + l2_penalty)
  }

  # Compute initial objective value to monitor convergence
  f_prev <- objective_f(beta)

  # Step 4: Coordinate Descent Loop ----
  # Corresponds to: for k = 1, 2, 3, ... and f is not converged do
  for (k in seq_len(max_iter)) {

    # Update each coordinate j = 1, ..., p sequentially using most recent beta values:
    # beta_j^k in arg min_{beta_j} f(beta_1^k, ..., beta_{j-1}^k, beta_j, beta_{j+1}^{k-1}, ..., beta_p^{k-1})
    for (j in seq_len(p)) {

      # Define 1D objective function holding all other coordinates fixed at current values
      coord_obj <- function(b_j) {
        b_temp <- beta
        b_temp[j] <- b_j
        objective_f(b_temp)
      }

      # Minimize the 1D objective with respect to beta_j
      # optimize() uses Brent's method, handling the non-differentiable L1 kink at 0 reliably
      opt <- optimize(coord_obj, interval = interval)

      # Snap near-zero values to exact 0 for sparsity induced by the L1 penalty
      beta[j] <- ifelse(abs(opt$minimum) < 1e-8, 0, opt$minimum)
    }

    # Step 5: Check convergence of objective function f ----
    f_curr <- objective_f(beta)
    if (abs(f_prev - f_curr) < tol) {
      break
    }
    f_prev <- f_curr
  }

  # Step 6: Return beta that minimized f ----
  return(list(
    beta = beta,
    objective_value = f_curr,
    iterations = k,
    converged = (k < max_iter)
  ))
}

# Example Usage ----
set.seed(42)
n <- 100
p <- 5
X_sim <- matrix(rnorm(n * p), nrow = n, ncol = p)
beta_true <- c(0.8, -0.5, 0, 0, 0.3)
Y_sim <- rpois(n, lambda = exp(X_sim %*% beta_true))

fit <- poisson_elastic_net(X = X_sim, Y = Y_sim, alpha1 = 1.0, alpha2 = 0.5)
print(fit)
