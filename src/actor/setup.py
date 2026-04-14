from setuptools import find_packages, setup

package_name = 'actor'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
    # Add this line to move your models/scalers to the share folder
    ('share/' + package_name, [
        'actor/dagger_spielberg_100m_0e_full_lap.pth', 
        'actor/lidar_autoencoder_64D.pth', 
        'actor/scalers_64D.npz',
        'actor/actor_model.pth', 
        'actor/lidar_autoencoder_16D.pth',
    ]),
],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='f1tenth',
    maintainer_email='f1tenth@todo.todo',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
		'actor_node=actor.actor_node:main',
		
		'blended_node_hardware=actor.blended_node_hardware:main',
		'at_agt_blend=actor.at_agt_blend:main',
		'actor=actor.actor:main',
        	'actor_model=actor.actor_model:main',
        	'actor_node=actor.actor_node:main',
        ],
        
    },
)
