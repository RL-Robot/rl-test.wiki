### Initialization
Import the `DeepQNetwork` class first

```python
from RL_brain import DeepQNetwork
```

Then, initialize the class  
`DeepQNetwork` requires the number of action it can take (size of output)  
`DeepQNetwork` requires the number of features provided for finding the best action (size of input)  
```python
modelRL= DeepQNetwork(number_of_actions, number_of_features,
                      learning_rate=0.01,
                      reward_decay=0.9,
                      e_greedy=0.9,
                      replace_target_iter=200,  # 每 200 步替换一次 target_net 的参数
                      memory_size=2000, # 记忆上限
                      # output_graph=True   # 是否输出 tensorboard 文件
                      )
```


### Learn (Experience replay)
```python
    def learn(self):
        # check to replace target parameters
                if self.memory_counter > self.memory_size:
            sample_index = np.random.choice(self.memory_size, size=self.batch_size)
        else:
            sample_index = np.random.choice(self.memory_counter, size=self.batch_size)
        batch_memory = self.memory[sample_index, :]
        _, cost = self.sess.run(
            [self._train_op, self.loss],
            feed_dict={
                self.s: batch_memory[:, :self.n_features],
                self.a: batch_memory[:, self.n_features],
                self.r: batch_memory[:, self.n_features + 1],
                self.s_: batch_memory[:, -self.n_features:],
            })
```
***
`self.memory_counter` is a counter of memory ; `self.memory_size` is the size of memory
The Experience replay will not replay step by step. we want to replay the experience randomly
***
```python
                self.s: batch_memory[:, :self.n_features],
                self.a: batch_memory[:, self.n_features],
                self.r: batch_memory[:, self.n_features + 1],
                self.s_: batch_memory[:, -self.n_features:],
```
***
### Save the model

```python
    self.saver = tf.train.Saver()
    sess = tf.Session()
    save_path = saver.save(sess, "/tmp/model.ckpt")
    print("Model saved in path: %s" % save_path)
```

***
`self.saver = tf.train.Saver()`
It is used to creat a saver to save

***
`sess = tf.Session()`
We need a session. It should include the var we want to save

***
`save_path = saver.save(sess, "/tmp/model.ckpt")`
Give a path to save output file
and run `saver.save(tf.session(),path)` to save
***
`checkpoint`
`model.ckpt.data-00000-of-00001`
`model.ckpt.index`
`model.ckpt.meta ` 
you should get those file if u are success save
### Load the saved model

```python

```
