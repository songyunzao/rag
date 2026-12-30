-- CreateTable
CREATE TABLE `documents` (
    `ordinal` BIGINT NOT NULL AUTO_INCREMENT,
    `id` CHAR(24) NOT NULL,
    `active` BOOLEAN NOT NULL,
    `access` VARCHAR(6) NOT NULL,
    `payload` JSON NOT NULL,

    UNIQUE INDEX `documents_id_key`(`id`),
    PRIMARY KEY (`ordinal`)
) DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
