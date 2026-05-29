"""ROS 2 compatible utilities for parsing general configuration dictionaries."""
from pathlib import Path
import numpy as np
import yaml
import os
import xacro
import re

def recursive_dict_update(default, custom):
    """Return a dict merged from default and custom"""
    if not isinstance(default, dict) or not isinstance(custom, dict):
        raise TypeError("Params of recursive_update should be dicts")

    for key in custom:
        if isinstance(custom[key], dict) and isinstance(default.get(key), dict):
            default[key] = recursive_dict_update(default[key], custom[key])
        else:
            default[key] = custom[key]

    return default

def parse_ros_path(path):
    """Parse ROS-style paths in ROS 2 (replaces rospack find)"""
    # Match $(find pkg), $(rospack find pkg), or package://pkg
    find_pattern = r'(?:\$\((?:find|rospack find) (\w+)\)|package://(\w+))'
    
    def replace_match(match):
        pkg_name = match.group(1) or match.group(2)  # Handle both capture groups
        try:
            return get_package_share_directory(pkg_name)
        except Exception as e:
            print(f"Error finding package '{pkg_name}': {e}")
            return match.group(0)  # Return original if not found
    
    resolved_path = re.sub(find_pattern, replace_match, path)
    return os.path.expandvars(resolved_path)

def get_absolute_folder_path(path, folder="sm2ith_bmpc"):
    """Get the absolute path of the folder containing the configuration file"""
    idx = path.find(folder)
    if idx != -1:
        abs_folder_path = path[:idx + len(folder)]
    else:
        abs_folder_path = path
    return abs_folder_path


def load_config(path, depth=0, max_depth=5):
    """Load configuration files"""
    if depth > max_depth:
        raise Exception(f"Maximum inclusion depth {max_depth} exceeded.")

    # full_path = parse_ros_path(path)
    full_path = path
    try:
        with open(full_path) as f:
            config = yaml.safe_load(f)
    except Exception as e:
        raise Exception(f"Failed to load config at {full_path}: {str(e)}")

    includes = config.pop("include", [])
    print(f"\nLoading configuration: {path} -> {full_path}")
    
    abs_folder_path = get_absolute_folder_path(full_path)

    includes_dict = {}
    for include in includes:
        include_path = os.path.join(abs_folder_path, include["package"], include["path"]) if isinstance(include, dict) else os.path.join(abs_folder_path, include["package"], include)
        try:
            include_config = load_config(include_path, depth+1, max_depth)
            print(f"Included {include_path} successfully")
            
            if isinstance(include, dict) and "key" in include:
                include_config = {include["key"]: include_config}
                
            includes_dict = recursive_dict_update(includes_dict, include_config)
        except Exception as e:
            print(f"Failed to include {include_path}: {str(e)}")
            continue

    return recursive_dict_update(includes_dict, config)

def parse_number(x, dtype=float):
    """Parse a number that might be a multiple of pi"""
    try:
        return dtype(x)
    except ValueError:
        if isinstance(x, str) and x.endswith("pi"):
            return float(x[:-2]) * np.pi
        raise ValueError(f"Could not convert {x} to number")

def parse_array_element(x):
    try:
        return [float(x)]
    except ValueError:
        if isinstance(x, str):
            if x.endswith("pi"):
                return [float(x[:-2]) * np.pi]
            if "rep" in x:
                y, n = x.split("rep")
                return float(y) * np.ones(int(n))
        raise ValueError(f"Could not convert {x} to array element")

def parse_array(a):
    """Parse a one-dimensional iterable into a numpy array"""
    return np.concatenate([parse_array_element(x) for x in a])

def parse_diag_matrix_dict(d):
    """Parse a dict containing a diagonal matrix"""
    scale = parse_number(d["scale"])
    diag = parse_array(d["diag"])
    return scale * np.diag(diag)

def millis_to_secs(ms):
    """Convert milliseconds to seconds"""
    return 0.001 * ms

def urdf_from_xacro(xacro_path_str, mappings=None):
    """Convert xacro to URDF with ROS 2 compatibility"""
    # Remove last part of xacro_path_str until we find "/"
    folder_path = xacro_path_str.rsplit("/", 1)[0]
    xacro_path = Path(xacro_path_str)
    urdf_path = xacro_path.with_suffix(".urdf")
    
    mappings = mappings or {}
    # add meshes folder position
    meshes_path_str = folder_path + "/meshes"
    mappings['meshes_path'] = meshes_path_str
    # add collision link and joints
    mappings["folder_path"] = folder_path
        
    doc = xacro.process_file(xacro_path, mappings=mappings)
    
    with open(urdf_path, "w") as f:
        f.write(doc.toprettyxml())
    
    return urdf_path.as_posix()

def parse_and_compile_urdf(d, max_runs=10, compare_existing=True):
    """Parse and compile URDF from xacro includes"""
    s = """<?xml version="1.0"?>
    <robot name="thing" xmlns:xacro="http://www.ros.org/wiki/xacro">"""
    s += "\n".join(xacro_include(parse_ros_path(incl)) for incl in d["includes"])
    s += "\n</robot>"

    doc = xacro.parse(s)
    mappings = d.get("args", {})
    
    for _ in range(max_runs):
        prev_xml = doc.toxml()
        xacro.process_doc(doc, mappings=mappings)
        if prev_xml == doc.toxml():
            break
    else:
        raise ValueError("URDF file did not converge")

    output_path = Path(parse_ros_path(d))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    new_content = doc.toprettyxml(indent="  ")
    
    if compare_existing and output_path.exists():
        with open(output_path) as f:
            if f.read() == new_content:
                print("URDF files are the same - not writing")
                return output_path.as_posix()
    
    with open(output_path, "w") as f:
        f.write(new_content)
    
    return output_path.as_posix()

def xacro_include(path):
    """Generate xacro include statement"""
    return f'<xacro:include filename="{parse_ros_path(path)}" />'

def parse_support_offset(d):
    """Parse x-y offset with optional polar coordinates"""
    x = d.get("x", 0)
    y = d.get("y", 0)
    if "r" in d and "θ" in d:
        x += d["r"] * np.cos(parse_number(d["θ"]))
        y += d["r"] * np.sin(parse_number(d["θ"]))
    return np.array([x, y])

def parse_local_half_extents(shape_config):
    """Parse half extents for different shape types"""
    type_ = shape_config["type"].lower()
    if type_ in ["cuboid", "right_triangular_prism"]:
        return 0.5 * np.array(shape_config["side_lengths"])
    elif type_ == "cylinder":
        r, h = shape_config["radius"], shape_config["height"]
        return 0.5 * np.array([np.sqrt(2)*r, np.sqrt(2)*r, h])
    raise ValueError(f"Unsupported shape type: {type_}")

def parse_to_yaml_dict(d):
    """Convert numpy arrays to lists for YAML serialization"""
    for key in d:
        if isinstance(d[key], dict):
            d[key] = parse_to_yaml_dict(d[key])
        elif isinstance(d[key], np.ndarray):
            d[key] = d[key].tolist()
    return d

def save_config_to_yaml(d, path):
    """Save configuration dictionary to YAML file"""
    d = parse_to_yaml_dict(d)
    with open(path, 'w') as f:
        yaml.dump(d, f, default_flow_style=False, sort_keys=False)

def parse_single_camera_yaml(dict_cam):
    """Load and merge camera parameters"""
    path_to_params = parse_ros_path(dict_cam["params"])
    return recursive_dict_update(dict_cam, load_config(path_to_params))