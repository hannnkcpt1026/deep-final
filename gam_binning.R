#df <- read.csv("data_processed.csv")

#dim(df)
#names(df)
#table(df$split)
#install.packages("mgcv")
#library(mgcv)

# ============================================================
# GAM Baseline - freMTPL2 Claim Frequency
# ============================================================

library(mgcv)

# 1. 讀取 Python 處理好的資料
df <- read.csv("data_processed_1.csv")

tr <- subset(df, split == "train")
va <- subset(df, split == "val")
te <- subset(df, split == "test")

cat("Train:", nrow(tr), "\n")
cat("Val:", nrow(va), "\n")
cat("Test:", nrow(te), "\n")

# 2. 類別變數轉為 factor
CAT <- c("VehBrand", "VehGas", "Area", "Region")

for (v in CAT) {
  df[[v]] <- factor(df[[v]])
}

# 重新切分，保留一致的 factor levels
tr <- subset(df, split == "train")
va <- subset(df, split == "val")
te <- subset(df, split == "test")

# 3. 建立 Poisson GAM
set.seed(2026)

gam_model <- bam(
  ClaimNb ~
    offset(log(Exposure)) +
    s(VehPower, k = 8) +
    s(VehAge, k = 10) +
    s(DrivAge, k = 12) +
    s(BonusMalus, k = 12) +
    s(LogDensity, k = 12) +
    VehBrand + VehGas + Area + Region,
  data = tr,
  family = poisson(link = "log"),
  method = "fREML",
  discrete = TRUE
)

# 4. 查看 GAM 結果
summary(gam_model)

# 5. 預測並計算 Poisson Deviance
poisson_deviance <- function(y, mu) {
  stopifnot(all(mu > 0))
  
  term <- ifelse(y == 0, 0, y * log(y / mu))
  
  2 * mean(term - (y - mu))
}

evaluate_gam <- function(model, data, name) {
  mu <- predict(
    model,
    newdata = data,
    type = "response"
  )
  
  dev <- poisson_deviance(data$ClaimNb, mu)
  ae <- sum(data$ClaimNb) / sum(mu)
  
  cat(sprintf(
    "%-5s | Deviance = %.5f | A/E = %.4f\n",
    name, dev, ae
  ))
  
  return(mu)
}

mu_train <- evaluate_gam(gam_model, tr, "train")
mu_val   <- evaluate_gam(gam_model, va, "val")
mu_test  <- evaluate_gam(gam_model, te, "test")

# 6. 儲存 GAM 預測結果
pred_test <- data.frame(
  IDpol = te$IDpol,
  ClaimNb = te$ClaimNb,
  Exposure = te$Exposure,
  mu_hat = mu_test,
  lambda_hat = mu_test / te$Exposure,
  model = "GAM"
)

write.csv(
  pred_test,
  "pred_test_GAM.csv",
  row.names = FALSE
)


# %%
# 7. 繪製五個 GAM 平滑效果

png(
  "gam_smooth_effects.png",
  width = 1500,
  height = 1000,
  res = 150
)

par(mfrow = c(2, 3),
    mar = c(4, 4, 3, 1))

for (i in 1:5) {
  plot(
    gam_model,
    select = i,
    shade = TRUE,
    shade.col = "lightblue",
    seWithMean = TRUE,
    rug = FALSE
  )
}

dev.off()

cat("五個 GAM 平滑效果圖已儲存\n")


# 儲存模型供後續分箱
saveRDS(gam_model, "gam_model.rds")


# %%
# 檢查不同車齡區間的資料量

tr$VehAgeGroup <- cut(
  tr$VehAge,
  breaks = c(-Inf, 5, 10, 20, 30, 40, Inf),
  labels = c("0-5", "6-10", "11-20",
             "21-30", "31-40", ">40")
)

age_summary <- aggregate(
  cbind(ClaimNb, Exposure) ~ VehAgeGroup,
  data = tr,
  FUN = sum
)

age_summary$n <- as.numeric(
  table(tr$VehAgeGroup)
)

age_summary$frequency <-
  age_summary$ClaimNb / age_summary$Exposure

print(age_summary)

# 檢查極端值
cat("VehAge >= 40:", sum(tr$VehAge >= 40), "\n")
cat("VehAge == 100:", sum(tr$VehAge == 100), "\n")
cat("BonusMalus >= 200:", sum(tr$BonusMalus >= 200), "\n")


# %%

# %%
# Step 2 修正版：擷取 GAM 平滑效果

NUM <- c(
  "VehPower",
  "VehAge",
  "DrivAge",
  "BonusMalus",
  "LogDensity"
)

smooth_data <- list()

for (v in NUM) {
  
  # 保留原始數值精度
  idx <- !duplicated(tr[[v]])
  
  newdata <- tr[idx, , drop = FALSE]
  
  x_values <- newdata[[v]]
  
  # 計算每個數值的保單數
  n_values <- tabulate(
    match(tr[[v]], x_values),
    nbins = length(x_values)
  )
  
  # 擷取 GAM 中對應的平滑效果
  term_name <- paste0("s(", v, ")")
  
  effect <- predict(
    gam_model,
    newdata = newdata,
    type = "terms",
    terms = term_name
  )
  
  dat <- data.frame(
    x = x_values,
    effect = as.numeric(effect),
    n = n_values
  )
  
  dat <- dat[order(dat$x), ]
  
  # 檢查資料
  stopifnot(
    !anyNA(dat),
    all(is.finite(dat$effect)),
    sum(dat$n) == nrow(tr)
  )
  
  smooth_data[[v]] <- dat
  
  write.csv(
    dat,
    paste0("smooth_", v, ".csv"),
    row.names = FALSE
  )
  
  cat(
    v,
    "| unique =", nrow(dat),
    "| NA =", sum(is.na(dat$effect)),
    "| total n =", sum(dat$n), "\n"
  )
}


install.packages("evtree")
# %%

# %%
library(evtree)

bin_models <- list()

for (v in NUM) {
  
  dat <- smooth_data[[v]]
  
  stopifnot(
    !anyNA(dat),
    all(is.finite(dat$effect)),
    sum(dat$n) == nrow(tr)
  )
  
  fit <- evtree(
    effect ~ x,
    data = dat,
    weights = dat$n,
    control = evtree.control(
      minbucket = 10000L,
      minsplit = 20000L,
      maxdepth = 3L,
      niterations = 1000L,
      ntrees = 30L,
      alpha = 1,
      seed = 2026L
    )
  )
  
  bin_models[[v]] <- fit
  
  cat("\n==========", v, "==========\n")
  print(fit)
}

saveRDS(bin_models, "bin_models.rds")


# ============================================================
# Step 4：產生 Binned Features
# ============================================================

# 五個需要分箱的數值變數
NUM <- c(
  "VehPower",
  "VehAge",
  "DrivAge",
  "BonusMalus",
  "LogDensity"
)

# 使用已訓練的 Evolutionary Trees
# 若重新開啟 R，才需要：
# bin_models <- readRDS("bin_models.rds")

df_binned <- df

for (v in NUM) {
  
  fit <- bin_models[[v]]
  
  # 對全部資料套用訓練集建立的分箱規則
  node_id <- predict(
    fit,
    newdata = data.frame(x = df_binned[[v]]),
    type = "node"
  )
  
  # 將葉節點編號轉成類別變數
  new_name <- paste0(v, "_bin")
  
  df_binned[[new_name]] <- factor(node_id)
  
  cat(
    v, "| 分箱數量 =",
    nlevels(df_binned[[new_name]]), "\n"
  )
}

# 檢查是否有缺失值
BIN <- paste0(NUM, "_bin")

stopifnot(
  !anyNA(df_binned[, BIN]),
  nrow(df_binned) == nrow(df)
)

# 儲存分箱後資料
write.csv(
  df_binned,
  "data_binned.csv",
  row.names = FALSE
)

cat("已儲存 data_binned.csv\n")

# ============================================================
# Step 5：建立 GLM-Binned
# ============================================================

tr_b <- subset(df_binned, split == "train")
va_b <- subset(df_binned, split == "val")
te_b <- subset(df_binned, split == "test")

# 確認訓練集有出現所有分箱類別
for (v in BIN) {
  stopifnot(
    all(as.character(unique(df_binned[[v]])) %in%
          as.character(unique(tr_b[[v]])))
  )
}

# 保留原本四個類別特徵
CAT <- c("VehBrand", "VehGas", "Area", "Region")

# 建立 GLM 公式
formula_binned <- as.formula(
  paste(
    "ClaimNb ~ offset(log(Exposure)) +",
    paste(c(BIN, CAT), collapse = " + ")
  )
)

# 訓練 GLM-Binned
glm_binned <- glm(
  formula_binned,
  family = poisson(link = "log"),
  data = tr_b
)

# 查看模型摘要
summary(glm_binned)

# 評估函數
evaluate_glm_binned <- function(model, data, name) {
  
  mu <- predict(
    model,
    newdata = data,
    type = "response"
  )
  
  dev <- poisson_deviance(data$ClaimNb, mu)
  
  ae <- sum(data$ClaimNb) / sum(mu)
  
  cat(sprintf(
    "%-5s | Deviance = %.5f | A/E = %.4f\n",
    name, dev, ae
  ))
  
  return(mu)
}

mu_b_train <- evaluate_glm_binned(
  glm_binned, tr_b, "train"
)

mu_b_val <- evaluate_glm_binned(
  glm_binned, va_b, "val"
)

mu_b_test <- evaluate_glm_binned(
  glm_binned, te_b, "test"
)

# 儲存測試集預測
pred_binned <- data.frame(
  IDpol = te_b$IDpol,
  ClaimNb = te_b$ClaimNb,
  Exposure = te_b$Exposure,
  mu_hat = mu_b_test,
  lambda_hat = mu_b_test / te_b$Exposure,
  model = "GLM-Binned"
)

write.csv(
  pred_binned,
  "pred_test_GLM_binned.csv",
  row.names = FALSE
)

saveRDS(glm_binned, "glm_binned.rds")



