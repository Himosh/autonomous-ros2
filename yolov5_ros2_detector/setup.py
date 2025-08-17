from setuptools import find_packages, setup
from glob import glob
from setuptools import setup
import os

package_name = 'yolov5_ros2_detector'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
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
            'yolov5_detector = yolov5_ros2_detector.yolov5_detector_node:main',
        ],
    },
)