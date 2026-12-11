output "backend_public_ip" {
  description = "Public IP of hireloop-backend EC2 instance"
  value       = aws_instance.hireloop_backend.public_ip
}

output "backend_api_url" {
  description = "Base URL of hireloop-backend FastAPI server"
  value       = "http://${aws_instance.hireloop_backend.public_ip}:8000"
}

output "db_endpoint" {
  description = "RDS PostgreSQL endpoint for hireloop-db"
  value       = aws_db_instance.hireloop_db.endpoint
}

output "db_password" {
  description = "Auto-generated RDS PostgreSQL password"
  value       = var.db_password != "" ? var.db_password : random_password.hireloop_db_password[0].result
  sensitive   = true
}

output "ssh_private_key_pem" {
  description = "Auto-generated SSH private key for hireloop-backend"
  value       = length(tls_private_key.hireloop_ssh) > 0 ? tls_private_key.hireloop_ssh[0].private_key_pem : ""
  sensitive   = true
}
