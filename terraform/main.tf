terraform {
  required_version = ">= 1.5.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
    tls = {
      source  = "hashicorp/tls"
      version = "~> 4.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"] # Canonical

  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"]
  }
}

resource "aws_security_group" "hireloop_backend_sg" {
  name        = "hireloop-backend-sg"
  description = "Security group for hireloop backend EC2"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "hireloop-backend-sg"
  }
}

resource "aws_security_group" "hireloop_db_sg" {
  name        = "hireloop-db-sg"
  description = "Allow PostgreSQL access only from hireloop-backend"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    from_port       = 5432
    to_port         = 5432
    protocol        = "tcp"
    security_groups = [aws_security_group.hireloop_backend_sg.id]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "hireloop-db-sg"
  }
}

resource "aws_db_subnet_group" "hireloop_db_subnets" {
  name       = "hireloop-db-subnet-group"
  subnet_ids = data.aws_subnets.default.ids

  tags = {
    Name = "hireloop-db-subnet-group"
  }
}

resource "tls_private_key" "hireloop_ssh" {
  count     = var.key_name == "" ? 1 : 0
  algorithm = "RSA"
  rsa_bits  = 4096
}

resource "aws_key_pair" "hireloop_key" {
  count      = var.key_name == "" ? 1 : 0
  key_name   = "hireloop-key"
  public_key = tls_private_key.hireloop_ssh[0].public_key_openssh
}

resource "random_password" "hireloop_db_password" {
  count   = var.db_password == "" ? 1 : 0
  length  = 16
  special = false
}

resource "aws_db_instance" "hireloop_db" {
  identifier             = "hireloop-db"
  engine                 = "postgres"
  engine_version         = "16"
  instance_class         = "db.t3.micro" # Free Tier eligible
  allocated_storage      = 20            # Free Tier eligible (up to 20 GB)
  db_name                = var.db_name
  username               = var.db_username
  password               = var.db_password != "" ? var.db_password : random_password.hireloop_db_password[0].result
  db_subnet_group_name   = aws_db_subnet_group.hireloop_db_subnets.name
  vpc_security_group_ids = [aws_security_group.hireloop_db_sg.id]
  skip_final_snapshot    = true
  publicly_accessible    = false

  tags = {
    Name = "hireloop-db"
  }
}

resource "aws_instance" "hireloop_backend" {
  ami                    = data.aws_ami.ubuntu.id
  instance_type          = var.instance_type
  key_name               = var.key_name != "" ? var.key_name : aws_key_pair.hireloop_key[0].key_name
  vpc_security_group_ids = [aws_security_group.hireloop_backend_sg.id]

  user_data = <<-EOF
              #!/bin/bash
              apt-get update -y
              apt-get install -y python3-venv python3-pip git nginx
              EOF

  tags = {
    Name = "hireloop-backend"
  }
}
