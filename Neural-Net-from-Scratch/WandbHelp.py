import wandb

class wbhelp():

    def set_configs(args):

        wandb_configs = {

        'wandb_project'		:  args.wandb_project,
        'wandb_entity'      :  args.wandb_entity,
        'dataset'           :  args.dataset,
        'epochs'            :  args.epochs,
        'batch_size'        :  args.batch_size,
        'loss'              :  args.loss,
        'optimizer'         :  args.optimizer,
        'learning_rate'     :  args.learning_rate,
        'momentum'          :  args.momentum,
        'beta'              :  args.beta,
        'beta1'             :  args.beta1,
        'beta2'             :  args.beta2,
        'epsilon'           :  args.epsilon,
        'weight_decay'      :  args.weight_decay,
        'weight_init'       :  args.weight_init,
        'num_layers'        :  args.num_layers,
        'hidden_size'       :  args.hidden_size,
        'activation'        :  args.activation,
        'output_activation' :  args.output_activation,
        }

        return wandb_configs
    
    def run_name(wandb_configs):

        run_name = "mnist_nhl_{}_sz_{}_a_{}_o_{}_lr_{}_e_{}_b_{}_l_{}_wi_{}".format(
            wandb_configs["num_layers"],
            wandb_configs["hidden_size"],
            wandb_configs["activation"],
            wandb_configs["optimizer"],
            wandb_configs["learning_rate"],
            wandb_configs["epochs"],
            wandb_configs["batch_size"],
            wandb_configs["loss"],
            wandb_configs["weight_init"]
        )

        return run_name
    
    def sweep_name(wandb_configs):

        sweep_name = "mnist_nhl_{}_sz_{}_a_{}_o_{}_lr_{}_e_{}_b_{}_l_{}_wi_{}".format(
            wandb_configs.num_layers,
            wandb_configs.hidden_size,
            wandb_configs.activation,
            wandb_configs.optimizer,
            wandb_configs.learning_rate,
            wandb_configs.epochs,
            wandb_configs.batch_size,
            wandb_configs.loss,
            wandb_configs.weight_init
        )

        return sweep_name