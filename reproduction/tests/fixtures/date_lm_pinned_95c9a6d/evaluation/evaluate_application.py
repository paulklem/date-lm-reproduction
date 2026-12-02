if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to the configuration file")
    parser.add_argument("--score_path", type=str, help="Path to the score")
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    evaluate_application(config)
