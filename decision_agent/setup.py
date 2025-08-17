from setuptools import find_packages, setup
import os

package_name = 'decision_agent'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
                # install the YAML into the package share
        (os.path.join('share', package_name), ['scenarios.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='himosh',
    maintainer_email='himosh@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'main_agent = decision_agent.agent_node:main',
        ],
    },
)
