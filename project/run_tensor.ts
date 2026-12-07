import { randomFloat } from "../src/helperfunctions.js"
import { Module, Parameter } from "../src/module.js"
import { Tensor } from "../src/tensor.js";
import { readStorageAsync, Shape, TensorData, writeStorage } from "../src/tensor_data.js"
import * as operators from "../src/operators.js"
import { Graph } from "./datasets.js";
import { Optimizer, SGD, SGDMomentum } from "../src/optim.js";

function sharedTensorData(values: ArrayLike<number>, shape: Shape): TensorData {
    const data = TensorData.fill(shape);
    writeStorage(data._storage, values);
    return data;
}

function RParam(...shape: Shape): Tensor{
    // Random tensor where each cell is -1 to 1 with shape as the shape
    const data = TensorData.fill(shape);
    const values = new Float32Array(data.size);
    for (let i = 0; i < values.length; i++)
        values[i] = randomFloat(-1, 1);
    writeStorage(data._storage, values);
    const tensor = new Tensor(data);
    tensor._requiresGrad(true);
    return tensor;
}

type ActivationFunction = "relu" | "sigmoid";

export interface NetworkLayer{
    layer: Layer;
    activationFunction: ActivationFunction
}

export abstract class Network extends Module{
    layers: NetworkLayer[];

    constructor(){
        super();
        this.layers = [];
    }

    forward(x: Tensor): Tensor{
        let h = x;
        for (let i = 0; i < this.layers.length; i++){
            h = this.layers[i].layer.forward(h);
            h = h[this.layers[i].activationFunction]();
        }
        return h;
    }

    addLayer(type: new (inSize: number, outSize: number) => Layer, activationFunction: ActivationFunction, inSize: number, outSize: number){
        let layer = new type(inSize, outSize);
        this.addModule(`layer_${this.layers.length}`, layer);
        this.layers.push({layer: layer, activationFunction: activationFunction});
    }
}

export abstract class Layer extends Module{
    inSize: number;
    outSize: number;
    constructor(inSize: number, outSize: number){
        super();
        this.inSize = inSize;
        this.outSize = outSize;
    }

    abstract forward(x: Tensor): Tensor;
}

export class Linear extends Layer{
    weights: Parameter;
    bias: Parameter;
    constructor(inSize: number, outSize: number){
        super(inSize, outSize);
        this.weights = this.addParameter(`weights`, RParam(inSize, outSize));
        this.bias = this.addParameter(`bias`, RParam(outSize));
    }

    forward(inputs: Tensor): Tensor{
        return inputs.matmul(this.weights.value as Tensor).add(this.bias.value as Tensor);

        /* we have matmul now so this is no longer needed
        // we want output = [batchsize, outsize]
        return (this.weights.value as Tensor) // first need to reshape weights and inputs so they can be multiplied together
            .view(1, this.inSize, this.outSize) // now [insize, outsize] is [1, insize, outsize]
            .mul(
                inputs.view(...inputs.shape(), 1) // now inputs is [batchsize, insize, 1]
            ) // so we are multiplying [1, insize, outsize] * [batchsize, insize, 1] = [batchsize, insize, outsize]
            .sum(1) // sum across insize so we have [batchsize, 1, outsize]
            .view(inputs.shape()[0], this.outSize) // actually reduce the dimensions by using view so now we have [batchsize, outsize]
            .add( // second we need to add bias [outsize]
                this.bias.value as Tensor
            ); // we can do [batchsize, outsize] + [outsize] since add will broadcast [outsize] to [batchsize, outsize]
        */
    }
}

export class SimpleNetwork extends Network {
    constructor() {
        super();
        //this.addLayer(Linear, "relu", 2, 2);
        this.addLayer(Linear, "sigmoid", 2, 1);
    }
}

function defaultLogFn(epoch: number, totalLoss: number, correct: number, losses: number): void{
    console.log(`Epoch ${epoch} loss ${totalLoss} correct ${correct}`);
}

export class TensorTrain{
    learningRate: number = 0;
    maxEpochs: number = 0;
    model: Network;
    optim: Optimizer;

    constructor(){
        this.model = new SimpleNetwork();
        this.optim = new SGD(this.model.parameters());
    }

    runOne(x: number[]): Tensor{
        return this.model.forward(new Tensor(sharedTensorData(x, [1, x.length])));
    }

    runMany(x: number[][]): Tensor{
        return this.model.forward(new Tensor(sharedTensorData(x.flat(), [x.length, x[0].length])));
    }

    async train(data: Graph, learningRate: number, maxEpochs: number = 500, logFn: Function = defaultLogFn): Promise<void>{
        this.optim = new SGDMomentum(this.model.parameters(), learningRate);
        this.learningRate = learningRate;
        this.maxEpochs = maxEpochs;
        let losses: number[] = [];

        const starttime = performance.now();

        for (let epoch = 1; epoch < maxEpochs + 1; epoch++){
            let totalLoss = 0;
            let correct = 0;
            this.optim.zeroGrad();
            
            let x = new Tensor(sharedTensorData(data.x.flat(), [data.x.length, data.x[0].length]));
            let y = new Tensor(sharedTensorData(data.y, [data.y.length]));

            let out: Tensor = this.model.forward(x).view(data.n);
            let prob = (out.mul(y)).add((out.sub(1).mul(y.sub(1))));
            let loss: Tensor = prob.add(1e-7).log().neg();
            // backpropagate
            (loss.div(data.n)).sum(0).view(1).backward();
            
            totalLoss = (await readStorageAsync(loss.sum(0).view(1).data._storage))[0]!;
            losses.push(totalLoss);

            this.optim.step();

            if (epoch % 10 === 0 || epoch == maxEpochs){
                let correct: number = (await readStorageAsync((out.detach().gt(0.5).eq(y)).sum(0).data._storage))[0]!;
                logFn(epoch, totalLoss, correct, losses);
            }
        }

        const endtime = performance.now();
        console.log(`Time to train took ${endtime - starttime}`);
    }
}