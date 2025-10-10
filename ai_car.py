import stable_baselines3 as sb3
import gym
import torch as th
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import numpy as np

device = th.device('cuda' if th.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

class CustomCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Flatten()
        )
        # احسب حجم الإخراج بعد الطبقات السابقة
        with th.no_grad():
            n_flatten = self.cnn(
                th.as_tensor(observation_space.sample()[None]).float()
            ).shape[1]
        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU()
        )

    def forward(self, observations):
        return self.linear(self.cnn(observations))

policy_kwargs = dict(
    features_extractor_class=CustomCNN,
    features_extractor_kwargs=dict(features_dim=128)
)

env = gym.make('CarRacing-v2', render_mode='human')
model = sb3.PPO('CnnPolicy', env, policy_kwargs=policy_kwargs, verbose=1)
model.learn(total_timesteps=100000)
model.save('car_racing_model')

obs, _ = env.reset()
while True:
    action, _states = model.predict(obs)
    obs, reward, done, info = env.step(action)
    env.render()
    if done:
        obs, _ = env.reset()
        model.save('temp_car_racing_model')
       
            
#ill doban input to commennt to help to learn driving car in car racing game
    class CarRacingEnv(gym.Env):
        def __init__(self):
            super(CarRacingEnv, self).__init__()
            self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
            self.observation_space = gym.spaces.Box(low=0, high=255, shape=(96, 96, 3), dtype=np.uint8)
            self.state = None
            self.done = False


        def reset(self):
            self.state = np.zeros((96, 96, 3), dtype=np.uint8)
            self.done = False
            return self.state

        def step(self, action):
            if self.done:
                raise Exception("Episode has ended. Please reset the environment.")
            # تحديث الحالة بناءً على الإجراء (action)
            # هنا يمكنك إضافة منطق محاكاة السيارة
            reward = 0.0
            self.done = np.random.rand() > 0.95
            return self.state, reward, self.done, {}


       
