CREATE DATABASE IF NOT EXISTS cyber_terrorism_detection
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE cyber_terrorism_detection;

CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(254) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
