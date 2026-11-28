# Example Usage ----
set.seed(42)
n <- 150
p <- 6

# Simulate predictors, sparse slopes, and Poisson count outcomes
X_sim <- matrix(rnorm(n * p), nrow = n, ncol = p)
beta_0_true <- 0.5
beta_slopes_true <- c(0.8, -0.6, 0, 0, 0.4, 0)
Y_sim <- rpois(n, lambda = exp(beta_0_true + X_sim %*% beta_slopes_true))

# Fit model and inspect convergence diagnostics
fit <- poisson_elastic_net(X = X_sim, Y = Y_sim, alpha1 = 1.5, alpha2 = 0.5, eps = 1e-6)

cat("Converged:", fit$converged, "| Iterations:", fit$iterations,
    "| Monotone:", fit$monotone_decreasing, "\n")
cat("Final objective:", round(fit$objective_value, 6),
    "| Max KKT violation:", formatC(fit$max_kkt_violation, format = "e", digits = 2), "\n\n")

print(fit$history, row.names = FALSE)
cat("\n")

comp <- data.frame(
  Parameter = names(fit$beta),
  True = c(beta_0_true, beta_slopes_true),
  Estimated = round(fit$beta, 5)
)
print(comp, row.names = FALSE)


# Make convergence plot
plot(
  x = fit$history$iter,
  y = fit$history$obj,
  type = "b",
  pch = 16,
  xlab = "Iteration",
  ylab = "Objective Value",
  main = "Convergence of Objective Function"
)
