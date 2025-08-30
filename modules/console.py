# CLI Parser

import argparse
import modules.build_dataset
import modules.train
import modules.predict
import modules.treat
import modules.plot
#import modules.convert
import modules.optimize


# Settings
INPUT_FORMATS_DATASET = ("fhi-aims", "vasp")
INPUT_FORMATS_NEW_DATA = ("geometry.in", "VESTA")
DESCRIPTORS = (
    "mindists",
    "cm",
    "cutcm",
    "ordered_cutcm",
    "cutcm_pauling", 
    "soap",
    "cutsoap",
    "mbtr", 
    "lmbtr",
    "lmbtrE",
    "lmbtr_concat",
    "acsf",
    "bonds",
    "electronic"
)
ML_ALGOS = ("linear", "ridge", "rfr", "krr", "mlp")
METHODS = (
    "pca",
)


def run_program(parser: argparse.ArgumentParser, args: argparse.Namespace):
    """Run the program

    Params
    ------
    parser: current argument parser
    args: current arguments in the parser namespace

    """

    # Run build train data program
    if args.command == "build_dataset":
        modules.build_dataset.run_all(
            args.input_format,
            args.descriptor,
            args.systems_folder,
            args.output_folder,
            args.ds_path,
            args.test_pct,
            args.rm_corr,
            args.delpospes,
            args.skip,
            args.seed,
            args.no_save,
            args.ds_model,
            args.ds_model2,
        )


    # Run train program
    if args.command == "train":
        modules.train.run_all(
            args.ml_algorithm,
            args.features_path,
            args.property_path,
            args.output_folder,
            args.hp_path,
            args.scale_data,
            args.tag,
        )


    # Run predictor program
    elif args.command == "predict":
        modules.predict.run_all(
            args.trained_model_file,
            args.features_path,
            args.scaler_path,
            args.output_folder,
            args.tag,
        )


    # Run convert program
    elif args.command == "convert":
        modules.convert.run_all(
            args.systems_folder,
            args.output_folder,
            args.descriptor,
            args.transform,
        )


    # Run feature treatment program
    elif args.command == "treat":
        modules.treat.run_all(
            args.treatment,
            args.output_folder,
            args.folders,
            args.scale_data,
            args.fit_test,
            args.pca_components,
        )


    # Run optuna program
    elif args.command == "optimize":
        modules.optimize.run_all(
            args.ml_algorithm,
            args.opt_path,
            args.features_path,
            args.property_path,
            args.scale_data,
        )


    # Run plot program
    elif args.command == "plot":
        modules.plot.run_all(
            args.output_folder,
            args.algorithm,
            args.plot_type,
            args.plot_out,
            args.output_folder2,
            args.color,
            args.title,
        )

def parse_build_dataset(parser: argparse.ArgumentParser):
    """Parse build train data parser

    Params
    ------
    parser: current build train data parser

    """

    # Positional arguments
    parser.add_argument(
        "input_format",
        help="What type of input format will be used",
        choices=INPUT_FORMATS_DATASET,
    )
    parser.add_argument(
        "descriptor",
        help="Which descriptor to use",
        choices=DESCRIPTORS,
    )
    parser.add_argument(
        "systems_folder",
        help="Path to folder containing the systems used for training",
        type=str,
    )
    parser.add_argument(
        "output_folder",
        help="Folder to output the files to (path must exist)",
        type=str,
    )

    # Optional arguments
    parser.add_argument(
        "--dspath",
        dest="ds_path",
        action="store",
        help="Path to file with settings for the selected descriptor",
    )
    parser.add_argument(
        "--testpct",
        dest="test_pct",
        action="store",
        help="Percentage of the data to be separated as testing",
    )
    parser.add_argument(
        "--rmcorr",
        dest="rm_corr",
        action="store",
        help="Columns with correlation above this value are removed",
    )
    parser.add_argument(
        "--delpospes",
        action='store_true',
        help="Delete data with positive PES from the dataset",
    )
    parser.add_argument(
        "--skip",
        dest="skip",
        action='store_true',
        default=False,
        help="Skip build data and use saved built files from previous saved execution",
    )
    parser.add_argument(
        "--seed",
        dest="seed",
        action='store',
        default=False,
        help="Seed for train-test split",
    )
    parser.add_argument(
        "--no_save",
        dest="no_save",
        action='store_true',
        default=False,
        help="Don't save built files (avoid overwritting big cache - 200 Gb dataset - for smaller sets such as External)",
    )
    parser.add_argument(
        "--dsmodel",
        dest="ds_model",
        action='store',
        default=False,
        help="Use already created and saved descriptor (NOTE: overrides ds_path configuration file, including site_size)",
    )
    parser.add_argument(
        "--dsmodel2",
        dest="ds_model2",
        action='store',
        default=False,
        help="Second ds_model for lmbtr k=3 term",
    )

    # Default behavior
    parser.set_defaults(func=run_program)


def parse_train(parser: argparse.ArgumentParser):
    """Parse train parser

    Params
    ------
    parser: current argument parser

    """

    # Positional arguments
    parser.add_argument(
        "ml_algorithm",
        help="Which Machine Learning model to use",
        choices=ML_ALGOS,
    )
    parser.add_argument(
        "features_path",
        help="Path to CSV file containing the features",
        type=str,
    )
    parser.add_argument(
        "property_path",
        help="Path to CSV file containing the property",
        type=str,
    )
    parser.add_argument(
        "output_folder",
        help="Folder to save BIN file with predictor and scaler parameters",
        type=str,
    )

    # Optional arguments
    parser.add_argument(
        "--hppath",
        dest="hp_path",
        action="store",
        help="Path to file with manually specified hyperparams for the model",
    )
    parser.add_argument(
        "--scaledata",
        dest="scale_data",
        action="store_true",
        help="Scale the training dataset and save the scaler parameters",
    )
    parser.add_argument(
        "--tag",
        dest="tag",
        action="store",
        default='',
        help="Tag for appending in output files.",
    )

    # Default behavior
    parser.set_defaults(func=run_program)


def parse_predict(parser):
    """Parse train parser"""

    # Positional arguments
    parser.add_argument(
        "trained_model_file",
        help="Path to file containing a valid trained ML model",
        type=str,
    )
    parser.add_argument(
        "features_path",
        help="Path to CSV file containing the features",
        type=str,
    )
    parser.add_argument(
        "scaler_path",
        help="Path to scaler used in the training",
        type=str,
    )
    parser.add_argument(
        "output_folder",
        help="Folder to save predicted properties",
        type=str,
    )
    parser.add_argument(
        "--tag",
        dest="tag",
        action="store",
        default='',
        help="Tag for appending in output files.",
    )


    # Default behavior
    parser.set_defaults(func=run_program)


def parse_convert(parser):
    """Parse convert parser"""

    # Positional arguments
    parser.add_argument(
        "systems_folder",
        help="Path to folder containing the systems to convert",
        type=str,
    )
    parser.add_argument(
        "output_folder",
        help="Path to the folder to output files",
        type=str,
    )
    parser.add_argument(
        "descriptor",
        help="Path to descriptor algorithm",
        type=str,
    )

    # Optinal arguments
    parser.add_argument(
        "--transform",
        dest='transform',
        action="store",
        help="Path to saved transformer",
        type=str,
    )

    # Default behavior
    parser.set_defaults(func=run_program)


def parse_treat(parser):
    """Parse treat parser"""

    # Positional arguments
    parser.add_argument(
        "treatment",
        help="Method for feature fitting / transformation / analysis",
        choices=['concat', 'pca_transform', 'pca_analysis', 'rfr_importance', 'shap'],
    )

    parser.add_argument(
        "output_folder",
        help="Path to the folder with output files",
        type=str,
    )
    # Optinal arguments
    parser.add_argument(
        "--folders",
        dest="folders",
        nargs='+',
        action="store",
        type=str,
        help="List of folders separated by space for concatenation with the output_folder (concat treatment option)",
    )
    parser.add_argument(
        "--scaledata",
        dest="scale_data",
        action="store_true",
        help="Scale set before applying tranformation",
    )
    parser.add_argument(
        "--fit_test",
        dest="fit_test",
        action="store_true",
        default='train',
        help="Set transformer to fit test set instead of train",
    )
    parser.add_argument(
        "--pca_components",
        dest="pca_components",
        action="store",
        default=0.99,
        type=float,
        help="Set number of PCs for PCA or fraction of variance to keep",
    )
    

    # Default behavior
    parser.set_defaults(func=run_program)


def parse_optimize(parser: argparse.ArgumentParser):
    """Parse optimize parser

    Params
    ------
    parser: current argument parser
    """

    # Positional arguments
    parser.add_argument(
        "ml_algorithm",
        help="Which Machine Learning model to use",
        choices=ML_ALGOS,
    )
    # Optional arguments
    parser.add_argument(
        "opt_path",
        help="Path to file with parameter optimization ranges and settings",
        type=str,
    )
    parser.add_argument(
        "features_path",
        help="Path to CSV file containing train features",
        type=str,
    )
    parser.add_argument(
        "property_path",
        help="Path to CSV file containing the property",
        type=str,
    )
    parser.add_argument(
        "--scaledata",
        dest="scale_data",
        action="store_true",
        default=False,
        help="Scale the training dataset and save the scaler parameters",
    )

    # Default behavior
    parser.set_defaults(func=run_program)


def parse_plot(parser: argparse.ArgumentParser):
    """Parse plot parser

    Params
    ------
    parser: current argument parser
    """

    # Positional arguments
    parser.add_argument(
        "output_folder",
        help="Output folder with predictions and data to be plotted",
        type=str,
    )
    parser.add_argument(
        "algorithm",
        help="Plot results from the (abbreviated) algorithm in output_folder",
        type=str,
    )
    parser.add_argument(
        "plot_type",
        help="Plot type",
        type=str,
        choices=['train', 'test', 'dual', 'comp']
    )
    parser.add_argument(
        "--out",
        dest="plot_out",
        action="store",
        default="plot_out",
        help="Plot output file",
    )
    parser.add_argument(
        "--output_folder2",
        dest="output_folder2",
        action="store",
        default="",
        help="Second outputfolder to get data from",
    )
    parser.add_argument(
        "--color",
        dest="color",
        action="store",
        default="dodgerblue",
        help="Color option for single plot",
    )
    parser.add_argument(
        "--title",
        dest="title",
        action="store",
        default="",
        help="Title for single plot",
    )

    # Default behavior
    parser.set_defaults(func=run_program)


def parse_all_args():
    """Parse all arguments"""

    # Main parser
    parser = argparse.ArgumentParser(
        prog="adspt.py",
        description="Trains ML models and predicts ΔEtot",
        epilog="See '<command> --help' to read about a specific sub-command.",
    )
    sub_parsers = parser.add_subparsers(dest="command", help="Sub-commands")

    # Build train data parser
    build_dataset_parser = sub_parsers.add_parser(
        "build_dataset", help="Build training dataset from a folder"
    )
    parse_build_dataset(build_dataset_parser)

    # Train parser
    train_parser = sub_parsers.add_parser(
        "train", help="Train a ML model to predict ΔEtot"
    )
    parse_train(train_parser)

    # Predict parser
    predict_parser = sub_parsers.add_parser(
        "predict", help="Predict ΔEtot using a trained ML model"
    )
    parse_predict(predict_parser)
    
    # Convert parser
    convert_parser = sub_parsers.add_parser(
        "convert", help="Convert new data to ML-friendly format"
    )
    parse_convert(convert_parser)

    # Treat parser
    treat_parser = sub_parsers.add_parser(
        "treat", help="Feature treatment through fit/transform methods and feature concatenation"
    )
    parse_treat(treat_parser)

    # Optimize parser
    optimize_parser = sub_parsers.add_parser(
        "optimize", help="Optimize ML algorithm to data"
    )
    parse_optimize(optimize_parser)

    # Plot parser
    plot_parser = sub_parsers.add_parser(
        "plot", help="Plot results"
    )
    parse_plot(plot_parser)
    
    # Parse everything
    args = parser.parse_args()
    if args.command is not None:
        args.func(parser, args)
    else:
        parser.print_help()


def main():
    parse_all_args()


if __name__ == "__main__":
    main()
