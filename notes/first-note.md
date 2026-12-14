首先，我所借用的这个代码是一层深度可分离卷积的模型，没有输入，也没有调用。只是告诉了模型是怎么组成的，收到数据怎么处理。

第一行表示的是引入pytorch里现有的神经网络组件，并命名为nn，比如nn.Conv2d的意思是：利用nn这个模块conv2d的功能。为什么引入，因为卷积运算这种的，可以不用自己写，直接引用就可以。
import torch.nn as nn

第三行则是定义一个类，我的理解是定义你自己写的网络模型，`depthwise_separable_conv` 是作者给这个类起的名字。（为什么要起名字因为是和要用nn.module里的通用方法，但我们自己有进行修改，所以是一种新的模型。）这个名字接下来可以理解为一种方法集合，也可以理解为一种新的模型，而方法通过继承得来的`nn.Module` 表示继承。它是 PyTorch 提供的父类，我们在它的基础上进行改造从而得到自己的模型。
class depthwise_separable_conv(nn.Module):

第四行和第九行则是定义函数，是模型的核心。这个模型由什么组成，有什么功能，怎么运行的都是接下来要写的。这里的init的是告诉python创建对象是要接收那些参数。第四行括号里的内容则是具体参数都是什么。
def __init__(self,nin, nout, kernel_size = 3, padding = 1, bias=False):  def forward(self, x):

第五行的意思是：通过depthwise_separable_conv找到nn.module，然后对当前对象self做一次初始化，而super意思则是从nn.module里找合适的方法。init则是找什么方法，找初始化的方法。
super(depthwise_separable_conv, self).__init__()

第六行和第七行则是模型主要的卷积形式，先是逐通道卷积，再是逐点卷积。主要是通过改变conv2d的输入输出和各种包含的数据设置来进行改进，并不是重新写模型代码。没有自己想象的高大上。
self.depthwise = nn.Conv2d(nin, nin, kernel_size=kernel_size, padding=padding, groups=nin, bias=bias)
self.pointwise = nn.Conv2d(nin, nout, kernel_size=1, bias=bias)

第九行则是如果要想利用这个模型的话，数据先通过那部分，再通过那部分。最后一行则是输出。
def forward(self, x):
        out = self.depthwise(x)
        out = self.pointwise(out)
        return out

综上，这些是我第一天的理解，后面会继续纠正错误，不断学习。
