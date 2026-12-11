variable "aws_region" {
  description = "AWS region to deploy hireloop backend and database"
  type        = string
  default     = "ap-south-1"
}

variable "instance_type" {
  description = "EC2 instance type (Free Tier eligible: t2.micro or t3.micro)"
  type        = string
  default     = "t2.micro"
}

variable "key_name" {
  description = "Optional existing EC2 Key Pair name; if empty, Terraform creates hireloop-key"
  type        = string
  default     = ""
}

variable "db_name" {
  description = "RDS database name"
  type        = string
  default     = "hireloop"
}

variable "db_username" {
  description = "RDS master username"
  type        = string
  default     = "hireloop_admin"
}

variable "db_password" {
  description = "Optional RDS master password; if empty, Terraform generates one"
  type        = string
  default     = ""
  sensitive   = true
}
