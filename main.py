import sys

from src.utils.run_helper import make_reproducible, print_run_header, run_location, select_device, skip_if_complete
from src.params.training_params import get_model_training_params, get_trigger_training_params
from src.models import build_model, build_surrogate, build_victim, load_victim
from test import clean_test, load_test_context, test_pretrained_trigger
from src.utils.results_helper import print_summary, save_results
from train import poison_model, train_model, train_trigger_model
from src.params.data_loader_params import get_dataloader_params
from src.params.attack_params import get_attack_params
from src.params.model_params import get_model_params
from src.data.data_factory import data_provider
from config.args import args_parser
from defend import defend


if __name__ == "__main__":

    args = args_parser()

    run_id = run_location(args)

    if skip_if_complete(args, run_id):

        sys.exit()

    make_reproducible(args)

    device_obj = select_device(args)

    data_config = get_dataloader_params(args)

    training_config = get_model_training_params(args, run_id=run_id)

    trigger_config = get_trigger_training_params(args, run_id=run_id)

    train_data, train_loader = data_provider(data_config, flag="train")

    val_data, val_loader = data_provider(data_config, flag="val")

    test_data, test_loader = data_provider(data_config, flag="test")

    num_classes = train_data.num_classes

    in_channels = train_data.num_node_features

    print_run_header(args, run_id, train_data, val_data, test_data)

    if args.attack == "none" and not (args.test or args.defense):

        print("\n--- Running Clean Training Mode ---")

        clean_model_params = get_model_params(args, "clean", in_channels=in_channels, num_classes=num_classes)

        clean_model = build_model(clean_model_params).to(device_obj)

        train_results = train_model(clean_model, train_loader, val_loader, training_config)

        test_results = clean_test(train_results.model, test_loader, device_obj, task=args.task)

        print_summary(train_results.history, test_results.accuracy)

        save_results(run_id, train_results, args, test_results)

    elif args.attack != "none" and not (args.test or args.defense):

        print("\n--- Running Backdoor Training Mode ---")

        surrogate_model = build_surrogate(args, in_channels, num_classes, device_obj)

        trigger_params = get_attack_params(args, train_data=train_data, in_channels=in_channels)

        trigger_results, ctx = train_trigger_model(surrogate_model, train_loader, val_loader, trigger_config, trigger_params)

        print_summary(trigger_results.history, trigger_results.surrogate_clean_acc)

        victim_model = build_victim(args, in_channels, num_classes, device_obj)

        poison_results = poison_model(victim_model, train_loader, val_loader, test_loader, args.target_class, training_config, ctx)

        print_summary(poison_results.history, poison_results.final_test_acc)

        save_results(run_id, poison_results, args, trigger_results=trigger_results, trigger_params=trigger_params)

    elif args.test or args.defense:

        print("\n--- Running Test Mode ---")

        ctx, checkpoint_path = load_test_context(args, test_loader, device_obj)

        victim_model = load_victim(args, in_channels, num_classes, checkpoint_path, device_obj)

        if args.defense:

            defend(args, run_id, victim_model, train_data, val_data, test_data, ctx)

        else:

            test_pretrained_trigger(victim_model, test_loader, device_obj, ctx, target_class=args.target_class, task=args.task)
