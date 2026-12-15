training_data = [(0,0), (1, 0), (2,0), (3,1)]

weight = 0.5

bias = -4


# how aggresivley we are adjusting the variables
learning_rate = 0.1

# weight and bias adjustment based on our expected and predicted value


for epoch in range(500):
    for x, expected in training_data:

        output = weight * x + bias

        #activation function it makes a prediction based on our current output
        #if the value is 1 that means that the number is 3 if its 0 then the number is not 3

        prediction = 1 if output >= 0 else 0

        #see how far the preidcted value is from the expectation
        error = expected - prediction

        weight += learning_rate * error * x 
        bias += learning_rate * error



print("Final weight:", weight)
print("Final bias:", bias)




