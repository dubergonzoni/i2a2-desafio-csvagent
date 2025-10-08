terraform {
  backend "gcs" {
    bucket = "i2a2-aiagents-terraform-state"
    prefix = "i2a2-desafio-csvagent/prod"
  }
}
