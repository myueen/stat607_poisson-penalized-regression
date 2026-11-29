source("poisson_penalized_regression.R")
source("grid_search_and_cv_for_alphas.R")

# Example Usage ----
set.seed(42)
n <- 150
p <- 6

# Simulate predictors, sparse slopes, and Poisson count outcomes
X_sim <- matrix(rnorm(n * p), nrow = n, ncol = p)
beta_0_true <- 0.5
beta_slopes_true <- c(0.8, -0.6, 0, 0, 0.4, 0)
Y_sim <- rpois(n, lambda = exp(beta_0_true + X_sim %*% beta_slopes_true))


# Run Grid Search on Simulated Data ----
# Define candidate grids for L1 (sparsity) and L2 (ridge shrinkage) penalty weights
alpha1_vals <- c(0.5, 1.5, 3, 6, 12)
alpha2_vals <- c(0, 0.25, 1, 4)

# Execute 5-fold cross-validation across all 6 x 4 = 24 hyperparameter pairs
cv_res <- cv_poisson_elastic_net(
  X = X_sim,
  Y = Y_sim,
  alpha1_grid = alpha1_vals,
  alpha2_grid = alpha2_vals,
  K = 5
)

# Print the top 10 hyperparameter combinations ranked by lowest mean validation loss
cat("Top 10 (alpha1, alpha2) Combinations:\n")
print(head(cv_res$grid_results, 10), row.names = FALSE)

# Print the single best (alpha1, alpha2) combination selected by CV
cat("\nBest Parameters:\n")
print(cv_res$best_params, row.names = FALSE)


# Compare the true data-generating parameters against the CV-tuned estimates
cat("\nTrue vs. CV-Tuned Estimated Parameters:\n")
comp_cv <- data.frame(
  Parameter = names(cv_res$best_fit$beta),
  True = c(beta_0_true, beta_slopes_true),
  CV_Estimated = round(cv_res$best_fit$beta, 5)
)
print(comp_cv, row.names = FALSE)


# Fit model and print basic convergence assessment
# fit <- poisson_elastic_net(X = X_sim, Y = Y_sim, alpha1 = cv_res$best_params$alpha1, alpha2 = cv_res$best_params$alpha2, eps = 1e-6)

cat("Converged:", cv_res$best_fit$converged, "| Iterations:", cv_res$best_fit$iterations,
    "| Monotone:", cv_res$best_fit$monotone_decreasing, "\n")
cat("Final objective:", round(cv_res$best_fit$objective_value, 6), "\n\n")

print(cv_res$best_fit$history, row.names = FALSE)
cat("\n")


# Make convergence plot
plot(
  x = cv_res$best_fit$history$iter,
  y = cv_res$best_fit$history$obj,
  type = "b",
  pch = 16,
  xlab = "Iteration",
  ylab = "Objective Value",
  main = "Convergence of Objective Function"
)



# Exclude the unpenalized intercept so metrics focus on penalized slope parameters
slopes <- comp_cv[comp_cv$Parameter != "(Intercept)", ]

# Compute Euclidean (L2) error across all slope estimates
l2_err <- sqrt(sum((slopes$CV_Estimated - slopes$True)^2))

# Compute root mean squared error (RMSE) per slope coefficient
rmse <- sqrt(mean((slopes$CV_Estimated - slopes$True)^2))

# Print summary metrics to the console
cat("Slope L2 Error:", round(l2_err, 5), "\n")
cat("Slope RMSE:    ", round(rmse, 5), "\n")




