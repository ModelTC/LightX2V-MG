if __name__ == "__main__":
    if __package__:
        from .post_magi2_t2av import submit
    else:
        from post_magi2_t2av import submit

    submit(
        prompt="Animate this scene smoothly with gentle camera motion and realistic ambient audio.",
        output="./magi2_i2av.mp4",
        image="assets/inputs/imgs/img_0.jpg",
    )
