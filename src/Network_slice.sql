USE [Network_slice];
GO

-- Check the input dataset schema
SELECT
  c.COLUMN_NAME,
  c.DATA_TYPE
FROM INFORMATION_SCHEMA.COLUMNS AS c
WHERE c.TABLE_SCHEMA = 'dbo'
  AND c.TABLE_NAME = 'network_dataset'
ORDER BY c.ORDINAL_POSITION;

-- Check the optimized output table schema
SELECT
  c.COLUMN_NAME,
  c.DATA_TYPE
FROM INFORMATION_SCHEMA.COLUMNS AS c
WHERE c.TABLE_SCHEMA = 'dbo'
  AND c.TABLE_NAME = 'optimization_network_dataset'
ORDER BY c.ORDINAL_POSITION;

-- Preview the original network dataset
IF OBJECT_ID('dbo.network_dataset', 'U') IS NOT NULL
BEGIN
  SELECT TOP (10)
    *
  FROM dbo.network_dataset;
END
ELSE
BEGIN
  SELECT 'dbo.network_dataset not found in Network_slice' AS message;
END;

-- Preview the optimized results written by the optimizer
IF OBJECT_ID('dbo.optimization_network_dataset', 'U') IS NOT NULL
BEGIN
  SELECT TOP (10)
    *
  FROM dbo.optimization_network_dataset;
END
ELSE
BEGIN
  SELECT 'dbo.optimization_network_dataset not found in Network_slice' AS message;
END;

