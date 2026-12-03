"""Main command-line entry point for the modular ML pipeline."""
import logging
from train import train_and_evaluate


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    logging.info("Starting Titanic survival prediction pipeline")
    results = train_and_evaluate()
    for model_name, metrics in results.items():
        logging.info("%s: %s", model_name, metrics)


if __name__ == "__main__":
    main()
