# Step 3. GLM-Raw (Poisson / Gamma) and GAM (mgcv::bam) on training data; GAM term curves.
# Outputs: freq_pred_classical1.csv, sev_pred_classical1.csv, gam_terms.csv
suppressMessages(library(mgcv))
nums <- c("VehPower","VehAge","DrivAge","BonusMalus","LogDensity")
cats <- c("VehBrand","VehGas","Area","Region")
prep <- function(d){ for(c in cats) d[[c]] <- factor(d[[c]]); d }
fr <- prep(read.csv("freq_clean.csv")); sv <- prep(read.csv("sev_clean.csv"))
# align factor levels of sev with freq
for(c in cats) sv[[c]] <- factor(as.character(sv[[c]]), levels=levels(fr[[c]]))
ftr <- fr[fr$split=="train",]; str <- sv[sv$split=="train",]
fml_raw <- as.formula(paste("~", paste(c(nums,cats), collapse="+")))
fml_gam <- as.formula(paste("~", paste(c(sprintf("s(%s,k=%d)", nums, c(9,10,10,10,10)), cats), collapse="+")))
t0 <- Sys.time()
glm_f <- glm(update(fml_raw, ClaimNb ~ .), offset=log(Exposure), family=poisson(), data=ftr)
gam_f <- bam(update(fml_gam, ClaimNb ~ . + offset(log(Exposure))), family=poisson(), data=ftr, method="fREML", discrete=TRUE, nthreads=2)
glm_s <- glm(update(fml_raw, Y ~ .), family=Gamma(link="log"), weights=Nsev, data=str,
             start=c(log(weighted.mean(str$Y,str$Nsev)), rep(0, ncol(model.matrix(fml_raw, str))-1)), control=glm.control(maxit=100))
gam_s <- bam(update(fml_gam, Y ~ .), family=Gamma(link="log"), weights=Nsev, data=str, method="fREML", discrete=TRUE, nthreads=2)
cat("fit time", format(Sys.time()-t0), "\n")
cat("GAM freq edf:", round(summary(gam_f)$edf,2), "\n"); cat("GAM sev edf:", round(summary(gam_s)$edf,2), "\n")
cat("glm conv", glm_f$converged, glm_s$converged, "\n")
# predictions on all rows
fr$mu_glm_raw <- predict(glm_f, newdata=fr, type="response") * 1  # offset included via newdata? check below
fr$mu_glm_raw <- exp(predict(glm_f, newdata=fr, type="link"))
fr$mu_gam <- predict(gam_f, newdata=fr, type="response")
sv$mu_glm_raw <- predict(glm_s, newdata=sv, type="response")
sv$mu_gam <- predict(gam_s, newdata=sv, type="response")
# term curves at unique training values, weighted by training policy counts
terms_out <- function(mod, tr, tag){
  res <- list()
  for(v in nums){
    tab <- as.data.frame(table(tr[[v]])); names(tab) <- c("x","w"); tab$x <- as.numeric(as.character(tab$x))
    nd <- tr[rep(1, nrow(tab)),]; nd[[v]] <- tab$x
    tm <- predict(mod, newdata=nd, type="terms")
    col <- grep(paste0("s\\(",v), colnames(tm))
    se <- predict(mod, newdata=nd, type="terms", se.fit=TRUE)$se.fit[,col]
    res[[v]] <- data.frame(part=tag, var=v, x=tab$x, w=tab$w, f=tm[,col], se=se)
  }
  do.call(rbind,res)
}
tf <- terms_out(gam_f, ftr, "freq"); ts <- terms_out(gam_s, str, "sev")
write.csv(rbind(tf,ts), "gam_terms.csv", row.names=FALSE)
write.csv(fr[,c("IDpol","split","mu_glm_raw","mu_gam")], "freq_pred_classical1.csv", row.names=FALSE)
write.csv(sv[,c("IDpol","split","mu_glm_raw","mu_gam")], "sev_pred_classical1.csv", row.names=FALSE)
# sanity: offset handling
chk <- sum(predict(glm_f, newdata=ftr, type="response")); cat("train sum mu", chk, "sum N", sum(ftr$ClaimNb), "\n")
