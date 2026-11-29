source("Poisson Penalized Regression/poisson_regression.R")
source("grid_search_and_cv_for_alphas.R")

library(dplyr)
library(tidyr)

# read dataset
cWBC <- read.csv("Final project/nature 2020 datatables update/cWBC.csv")
cPIDMETA <- read.csv("Final project/nature 2020 datatables update/cPIDMETA.csv") # patients
cMISAMPLES <- read.csv("Final project/nature 2020 datatables update/cMISAMPLES.csv")
cMED <- read.csv("Final project/nature 2020 datatables update/cMED.csv")
cINFECTION <- read.csv("Final project/nature 2020 datatables update/cINFECTION.csv")
cHCTMETA <- read.csv("Final project/nature 2020 datatables update/cHCTMETA.csv")
cGENUS <- read.csv("Final project/nature 2020 datatables update/cGENUS.csv")
cFMT_analysis <- read.csv("Final project/nature 2020 datatables update/cFMT_analysis.csv")
cDUKE_WBC <- read.csv("Final project/nature 2020 datatables update/cDUKE__WBC.csv")
cDUKE_MED <- read.csv("Final project/nature 2020 datatables update/cDUKE__MED.csv")
cDUKE_GENUS <- read.csv("Final project/nature 2020 datatables update/cDUKE__GENUS.csv")


# Put loaded data frames into a named list
datasets <- list(
  cWBC         = cWBC,
  cPIDMETA     = cPIDMETA,
  cMISAMPLES   = cMISAMPLES,
  cMED         = cMED,
  cINFECTION   = cINFECTION,
  cHCTMETA     = cHCTMETA,
  cGENUS       = cGENUS,
  cFMT_analysis = cFMT_analysis,
  cDUKE_WBC    = cDUKE_WBC,
  cDUKE_MED    = cDUKE_MED,
  cDUKE_GENUS  = cDUKE_GENUS
)

# Print column names for each data frame
for (nm in names(datasets)) {
  cat("=== ", nm, " (ncol = ", ncol(datasets[[nm]]), ") ===\n", sep = "")
  print(names(datasets[[nm]]))
  cat("\n")
}



# 1. Check exact values first
print(unique(cWBC$wbc))
print(unique(cWBC$exclude_reason))

# 2. Clean and filter cWBC (using case-insensitive match for neutrophils/wbc)
wbc_clean <- cWBC %>%
  select(-any_of("X")) %>%
  filter(
    grepl("neutrophil", wbc, ignore.case = TRUE), # <-- CHANGE "neutrophil" to "wbc" or "lymph" as needed
    is.na(exclude_reason) | exclude_reason == ""
  ) %>%
  mutate(
    pid = as.character(pid),
    anon.date = as.character(anon.date),
    anon.bmt.date = as.character(anon.bmt.date)
  ) %>%
  group_by(pid, anon.date, anon.bmt.date, eday) %>%
  summarise(wbc_count = mean(count, na.rm = TRUE), .groups = "drop")

# 3. Clean cMISAMPLES, cPIDMETA, cHCTMETA with matching key types
mi_clean <- cMISAMPLES %>%
  mutate(
    pid = as.character(pid),
    anon.date = as.character(anon_date)
  ) %>%
  group_by(pid, anon.date) %>%
  summarise(inverseSimpson = mean(inverseSimpson, na.rm = TRUE), .groups = "drop")

pid_clean <- cPIDMETA %>%
  mutate(pid = as.character(pid)) %>%
  select(pid, age, sex) %>%
  distinct()

hct_clean <- cHCTMETA %>%
  mutate(
    pid = as.character(pid),
    anon.bmt.date = as.character(anon.bmt.date)
  ) %>%
  select(pid, anon.bmt.date, hct.source) %>%
  distinct()

# 4. Merge and check counts at each step
df_merged <- mi_clean %>%
  inner_join(wbc_clean, by = c("pid", "anon.date")) %>%
  inner_join(hct_clean, by = c("pid", "anon.bmt.date")) %>%
  inner_join(pid_clean, by = "pid") %>%
  drop_na(inverseSimpson, age, hct.source, wbc_count) %>%
  mutate(hct.source = droplevels(as.factor(hct.source)))

print(dim(df_merged))
print(table(df_merged$hct.source))

# 5. Build X and Y (safely handles 1 or 2+ levels of hct.source)
if (nlevels(df_merged$hct.source) >= 2) {
  X <- model.matrix(~ inverseSimpson + age + hct.source, data = df_merged)
} else {
  warning("hct.source has fewer than 2 levels; omitting from model.matrix")
  X <- model.matrix(~ inverseSimpson + age, data = df_merged)
}
Y <- df_merged$wbc_count

cat("Dimensions of X:", dim(X), "\n")

# 5. Fit Poisson Elastic Net model ----
# Convert K/uL to integer cell counts per uL
Y_int <- as.integer(round(Y * 1000))

# Drop the duplicate intercept column from X (leaving the 5 predictors)
X_clean <- X[, -1, drop = FALSE]


# Run 5-Fold Patient-Grouped Grid Search ----
alpha1_vals <- c(0, 100, 1000, 10000, 50000, 200000)
alpha2_vals <- c(0, 100, 1000, 10000, 50000)

cv_res <- cv_poisson_elastic_net(
  X = X_clean,
  Y = Y_int,
  alpha1_grid = alpha1_vals,
  alpha2_grid = alpha2_vals,
  K = 5,
  groups = df_merged$pid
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
