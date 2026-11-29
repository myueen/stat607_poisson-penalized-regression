source("poisson_penalized_regression.R")
source("grid_search_and_cv_for_alphas.R")

X_clean <- read.csv("preprocessed_data/X_clean.csv")
Y_int <- read.csv("preprocessed_data/Y_int.csv")
pid <- read.csv("preprocessed_data/pid.csv")


# Run 5-Fold Patient-Grouped Grid Search ----
alpha1_vals <- c(0, 100, 1000, 10000, 50000, 200000)
alpha2_vals <- c(0, 100, 1000, 10000, 50000)

cv_res <- cv_poisson_elastic_net(
  X = X_clean,
  Y = Y_int,
  alpha1_grid = alpha1_vals,
  alpha2_grid = alpha2_vals,
  K = 5,
  groups = pid
)

cat("Top 10 (alpha1, alpha2) Combinations:\n")
print(head(cv_res$grid_results, 10), row.names = FALSE)

cat("\nBest Hyperparameters:\n")
print(cv_res$best_params, row.names = FALSE)

# Extract the final refitted model using optimal (alpha1, alpha2)
fit <- cv_res$best_fit
names(fit$beta) <- c("(Intercept)", colnames(X_clean))

cat("\nConverged:", fit$converged, "| Iterations:", fit$iterations,
    "| Monotone:", fit$monotone_decreasing, "\n")
cat("Final objective:", round(fit$objective_value, 6), "\n\n")

coef_table <- data.frame(
  Parameter = names(fit$beta),
  Estimate = round(fit$beta, 5)
)
print(coef_table, row.names = FALSE)

# 5. Plot Convergence of the Best Refitted Model ----
plot(
  fit$history$iter,
  fit$history$obj,
  type = "b",
  pch = 16,
  col = "steelblue",
  lwd = 2,
  xlab = "Iteration",
  ylab = "Objective Function f(beta)",
  main = paste0("Convergence (alpha1 = ", cv_res$best_params$alpha1,
                ", alpha2 = ", cv_res$best_params$alpha2, ")")
)
