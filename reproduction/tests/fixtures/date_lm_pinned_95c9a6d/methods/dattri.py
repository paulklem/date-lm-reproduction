def attribute(args):
    attributor.cache(train_loader)
    scores = attributor.attribute(train_loader, ref_loader)

    save_path = Path(args.save_path) / f"{args.method}.pt"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if args.task == "Toxicity/Bias":
        scores = torch.mean(scores,dim = 1).tolist()
    elif args.task == "Counterfact" or args.task == "ftrace":
        scores = scores.transpose(0,1).tolist()
    else:
        raise NotImplementedError(f"Task '{args.task}' not implemented.")
    with open(save_path,"w") as f:
        json.dump(scores,f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to the configuration file")
    args = parser.parse_args()
    config = OmegaConf.load(args.config_path)
    attribute(config)
