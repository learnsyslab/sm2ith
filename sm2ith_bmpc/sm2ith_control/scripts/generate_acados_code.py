if __name__ == "__main__":
    """
        Generate C code for acados ocp solver using the configuration file provided as argument. 
        The generated code will be placed in the folder specified in the config file under controller.acados.name. 
        If the name argument is provided, it will overwrite the name in the config file.
        The generated code will be in Cython format, which allows for easy integration with Python and efficient execution.
    """
    import os
    from sm2ith_utils import parsing
    import argparse

    import sm2ith_control.HTMPC as HTMPC
    import sm2ith_control.WholeBody as WholeBody

    parser = argparse.ArgumentParser()
    parser.add_argument('-c', "--config", required=True, help="Path to config file.")
    parser.add_argument('-n', "--name", default="", required=False, help="Name Identifier for acados ocp. This will overwrite the name in the config file if provided.")
    
    args = parser.parse_args()

    config = parsing.load_config(args.config)
    if args.name != "":
        config["controller"]["acados"]["name"] = args.name
    
    config["controller"]["project_folder_path"] = parsing.get_absolute_folder_path(args.config)
    
    config["controller"]["acados"]["cython"]["enabled"] = True
    config["controller"]["acados"]["cython"]["action"] = "generate"

    ctrl_config = config["controller"]
    control_class = getattr(HTMPC, ctrl_config["type"], None)
    if control_class is None:
        control_class = getattr(WholeBody, ctrl_config["type"], None)

    controller = control_class(ctrl_config)