# Export the ADH datasets of the bartik.weight R package (GPSS 2020) to CSV.
# Uses base R only: the .rda files are deserialised; no package code is run.
# Usage: Rscript scripts/export_gpss.R <dir with .rda files> <output dir>
args <- commandArgs(trailingOnly = TRUE)
dir.create(args[2], showWarnings = FALSE, recursive = TRUE)
for (f in c("ADH_master", "ADH_local_wide", "ADH_global")) {
  e <- new.env()
  load(file.path(args[1], paste0(f, ".rda")), envir = e)
  d <- as.data.frame(get(f, envir = e))
  write.csv(d, file.path(args[2], paste0(f, ".csv")), row.names = FALSE)
}
cat("GPSS ADH data written to", args[2], "\n")
