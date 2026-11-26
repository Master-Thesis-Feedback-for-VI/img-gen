use std::{env, ffi::OsString, path::Path, process::Stdio};

use eyre::{OptionExt, Result, WrapErr, ensure};
use serde::{Serialize, de::DeserializeOwned};
use tokio::{
    io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
};

use super::{Region, detect_faces, detect_faces_in_people, load_detector};

pub(crate) const WORKER_ARG: &str = "--face-worker";

// face_id and the object detector each create a process-wide ONNX Runtime environment.
pub(crate) struct FaceWorker {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl FaceWorker {
    pub(crate) async fn start(output_dir: &Path) -> Result<Self> {
        let executable = env::current_exe().wrap_err("Could not find the current executable")?;
        let mut child = Command::new(executable)
            .arg(WORKER_ARG)
            .arg("--output-dir")
            .arg(output_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .wrap_err("Could not start the face worker")?;
        let input = child
            .stdin
            .take()
            .ok_or_eyre("Face worker stdin is unavailable")?;
        let stdout = child
            .stdout
            .take()
            .ok_or_eyre("Face worker stdout is unavailable")?;
        let mut output = BufReader::new(stdout);
        read_reply::<()>(&mut output)
            .await
            .wrap_err("Face worker failed to initialize")?;
        Ok(Self {
            child,
            input,
            output,
        })
    }

    pub(crate) async fn scan(
        &mut self,
        path: &Path,
        scan_full_image: bool,
        people: &[Region],
    ) -> Result<Vec<Region>> {
        if !scan_full_image && people.is_empty() {
            return Ok(Vec::new());
        }
        send_message(
            &mut self.input,
            &(path.as_os_str(), scan_full_image, people),
        )
        .await?;
        read_reply(&mut self.output).await
    }

    pub(crate) async fn finish(self) -> Result<()> {
        let Self {
            mut child, input, ..
        } = self;
        drop(input);
        let status = child
            .wait()
            .await
            .wrap_err("Could not wait for the face worker")?;
        ensure!(status.success(), "Face worker exited with {status}");
        Ok(())
    }
}

pub(crate) async fn run_worker(output_dir: &Path) -> Result<()> {
    let mut detector = load_detector(output_dir)
        .await
        .wrap_err("Could not initialize face detection")?;
    let mut input = BufReader::new(tokio::io::stdin());
    let mut output = tokio::io::stdout();
    send_message(&mut output, &()).await?;

    while let Some((path, scan_full_image, people)) =
        read_message::<(OsString, bool, Vec<Region>)>(&mut input).await?
    {
        let path = Path::new(&path);
        let image = image::open(path)
            .wrap_err_with(|| format!("Face worker could not open {}", path.display()))?;
        let mut faces = if scan_full_image {
            detect_faces(&mut detector, &image)
                .wrap_err_with(|| format!("Face detection failed for {}", path.display()))?
        } else {
            Vec::new()
        };
        detect_faces_in_people(&mut detector, &image, &people, &mut faces).wrap_err_with(|| {
            format!(
                "Face detection in person crops failed for {}",
                path.display()
            )
        })?;
        send_message(&mut output, &faces).await?;
    }
    Ok(())
}

async fn send_message<T: Serialize + ?Sized>(
    output: &mut (impl AsyncWrite + Unpin),
    value: &T,
) -> Result<()> {
    let mut bytes = serde_json::to_vec(value).wrap_err("Could not encode a face worker message")?;
    bytes.push(b'\n');
    output
        .write_all(&bytes)
        .await
        .wrap_err("Could not write a face worker message")?;
    output
        .flush()
        .await
        .wrap_err("Could not flush a face worker message")?;
    Ok(())
}

async fn read_message<T: DeserializeOwned>(
    input: &mut (impl AsyncBufRead + Unpin),
) -> Result<Option<T>> {
    let mut line = String::new();
    if input
        .read_line(&mut line)
        .await
        .wrap_err("Could not read a face worker message")?
        == 0
    {
        return Ok(None);
    }
    serde_json::from_str(&line)
        .map(Some)
        .wrap_err("Could not decode a face worker message")
}

async fn read_reply<T: DeserializeOwned>(output: &mut (impl AsyncBufRead + Unpin)) -> Result<T> {
    read_message(output)
        .await?
        .ok_or_eyre("Face worker closed its output")
}
