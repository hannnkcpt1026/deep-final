# Step 13. Severity GLM-Raw, GAM, GLM-Binned predictions for every policy.
# Outputs: sev_pred_allpolicies.csv
suppressMessages(library(mgcv))
nums <- c("VehPower","VehAge","DrivAge","BonusMalus","LogDensity"); cats <- c("VehBrand","VehGas","Area","Region"); bins <- paste0(nums,"_bin")
fr <- read.csv("freq_sevbins.csv"); sv <- read.csv("sev_binned.csv")
for(c in cats){ fr[[c]] <- factor(fr[[c]]); sv[[c]] <- factor(as.character(sv[[c]]), levels=levels(fr[[c]])) }
for(b in bins){ sv[[b]] <- factor(sv[[b]]); fr[[b]] <- factor(fr[[b]], levels=levels(sv[[b]])) }
str <- sv[sv$split=="train",]
for(b in bins){ rs <- names(which.max(table(str[[b]]))); sv[[b]] <- relevel(sv[[b]], rs); str[[b]] <- relevel(str[[b]], rs); fr[[b]] <- relevel(fr[[b]], rs) }
fml_raw <- as.formula(paste("~", paste(c(nums,cats), collapse="+")))
fml_gam <- as.formula(paste("~", paste(c(sprintf("s(%s,k=%d)", nums, c(9,10,10,10,10)), cats), collapse="+")))
fml_bin <- as.formula(paste("~", paste(c(bins,cats), collapse="+")))
st <- function(f) c(log(weighted.mean(str$Y,str$Nsev)), rep(0, ncol(model.matrix(f,str))-1))
glm_s <- glm(update(fml_raw, Y ~ .), family=Gamma(link="log"), weights=Nsev, data=str, start=st(fml_raw), control=glm.control(maxit=100))
gam_s <- bam(update(fml_gam, Y ~ .), family=Gamma(link="log"), weights=Nsev, data=str, method="fREML", discrete=TRUE, nthreads=2)
gs <- glm(update(fml_bin, Y ~ .), family=Gamma(link="log"), weights=Nsev, data=str, start=st(fml_bin), control=glm.control(maxit=100))
# consistency with earlier predictions on sev policies
old <- read.csv("sev_pred_classical1.csv"); old2 <- read.csv("sev_pred_classical2.csv")
cat("max diff raw", max(abs(predict(glm_s,newdata=sv,type="response")-old$mu_glm_raw)), " gam", max(abs(predict(gam_s,newdata=sv,type="response")-old$mu_gam)),
    " bin", max(abs(predict(gs,newdata=sv,type="response")-old2$mu_glm_bin)), "\n")
out <- data.frame(IDpol=fr$IDpol, sev_glm_raw=predict(glm_s,newdata=fr,type="response"), sev_gam=predict(gam_s,newdata=fr,type="response"), sev_glm_bin=predict(gs,newdata=fr,type="response"))
write.csv(out, "sev_pred_allpolicies.csv", row.names=FALSE); cat("rows", nrow(out), "NA", sum(is.na(out)), "\n")
