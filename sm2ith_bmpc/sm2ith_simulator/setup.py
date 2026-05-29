from setuptools import setup

package_name = "sm2ith_simulator"

setup_args = setup(
    name=package_name,
    version="0.0.1",
    maintainer="Francesco D'Orazio",
    maintainer_email="dorazio@diag.uniroma1.it",
    description="The sm2ith_simulator package",
    license="BSD",
    install_requires=['setuptools'],
    zip_safe=True,
    packages=[package_name],
    package_dir={"": "src"},
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    entry_points={'console_scripts': [],},
)