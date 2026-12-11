# Step 6. GLM-Binned (Poisson / Gamma) with bin factors.
# Outputs: freq_pred_classical2.csv, sev_pred_classical2.csv
nums <- c("VehPower","VehAge","DrivAge","BonusMalus","LogDensity"); cats <- c("VehBrand","VehGas","Area","Region")
bins <- paste0(nums,"_bin")
fr <- read.csv("freq_binned.csv"); sv <- read.csv("sev_binned.csv")
for(c in cats){ fr[[c]] <- factor(fr[[c]]); sv[[c]] <- factor(as.character(sv[[c]]), levels=levels(fr[[c]])) }
for(b in bins){ fr[[b]] <- factor(fr[[b]]); sv[[b]] <- factor(sv[[b]]) }
# reference = bin with largest training exposure / count (Henckaerts convention)
ftr <- fr[fr$split=="train",]; str <- sv[sv$split=="train",]
for(b in bins){
  rf <- names(which.max(tapply(ftr$Exposure, ftr[[b]], sum))); fr[[b]] <- relevel(fr[[b]], rf); ftr[[b]] <- relevel(ftr[[b]], rf)
  rs <- names(which.max(table(str[[b]]))); sv[[b]] <- relevel(sv[[b]], rs); str[[b]] <- relevel(str[[b]], rs)
}
fml <- as.formula(paste("~", paste(c(bins,cats), collapse="+")))
gf <- glm(update(fml, ClaimNb ~ .), offset=log(Exposure), family=poisson(), data=ftr)
gs <- glm(update(fml, Y ~ .), family=Gamma(link="log"), weights=Nsev, data=str,
          start=c(log(weighted.mean(str$Y,str$Nsev)), rep(0, ncol(model.matrix(fml,str))-1)), control=glm.control(maxit=100))
cat("conv", gf$converged, gs$converged, "\n")
fr$mu_glm_bin <- exp(predict(gf, newdata=fr, type="link")); sv$mu_glm_bin <- predict(gs, newdata=sv, type="response")
write.csv(fr[,c("IDpol","mu_glm_bin")], "freq_pred_classical2.csv", row.names=FALSE)
write.csv(sv[,c("IDpol","mu_glm_bin")], "sev_pred_classical2.csv", row.names=FALSE)
cat("train sums", sum(fr$mu_glm_bin[fr$split=="train"]), sum(ftr$ClaimNb), "\n")
