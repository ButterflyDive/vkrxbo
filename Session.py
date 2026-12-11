# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Process-wide singleton holding the SparkSession and the application logger."""

import logging
import os
from threading import Lock

from pyspark import SparkConf
from pyspark.sql import SparkSession

from utils.const import APP_NAME, APP_VERSION


class Session:
    """Thread-safe singleton managing SparkSession and application logger."""

    _instance = None
    _lock = Lock()

    _app_name = APP_NAME
    _app_version = APP_VERSION

    def __init__(self):
        raise RuntimeError("Use Session.get_instance() instead of direct instantiation.")

    @classmethod
    def get_instance(cls):
        """Return the single shared instance (thread-safe)."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    inst = object.__new__(cls)
                    inst._initialize()
                    cls._instance = inst
        return cls._instance

    def _initialize(self):
        """Initialize logger and Spark session."""
        self.logger = self._setup_logger()
        self.logger.info(f"Starting {self._app_name} v{self._app_version}")

        self.spark = self._setup_spark()
        self.spark.sparkContext.setLogLevel("WARN")

    def _setup_logger(self) -> logging.Logger:
        """Configure a global logger (no duplicate handlers)."""
        logger = logging.getLogger(self._app_name)
        logger.setLevel(logging.INFO)

        # Avoid duplicate handlers
        if logger.hasHandlers():
            logger.handlers.clear()

        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
        handler.setFormatter(fmt)
        logger.addHandler(handler)

        logger.propagate = False
        return logger

    def _setup_spark(self) -> SparkSession:
        """Initialize a stable local SparkSession for development and Streamlit."""
        spark_master = os.getenv("SPARK_MASTER", "local[*]")

        conf = (
            SparkConf()
            .setAppName(self._app_name)
            .setMaster(spark_master)
            .set("spark.sql.shuffle.partitions", "4")
            .set("spark.sql.execution.arrow.pyspark.enabled", "true")
            .set("spark.sql.adaptive.enabled", "true")
            .set("spark.sql.execution.arrow.maxRecordsPerBatch", "50000")
            .set("spark.ui.enabled", "false")
            .set("spark.ui.showConsoleProgress", "false")
            .set("spark.driver.bindAddress", "127.0.0.1")
            .set("spark.driver.host", "127.0.0.1")
            .set("spark.driver.memory", "1g")
            .set("spark.executor.memory", "1g")
        )

        try:
            spark = SparkSession.builder.config(conf=conf).getOrCreate()
            spark.range(1).count()  # quick test
            self.logger.info("SparkSession initialized successfully.")
        except Exception as e:
            self.logger.error(f"SparkSession initialization failed: {e}")
            raise
        return spark

    def get_logger(self) -> logging.Logger:
        """Return the global logger instance."""
        return self.logger

    def get_spark_session(self) -> SparkSession:
        """Return the active SparkSession."""
        return self.spark
