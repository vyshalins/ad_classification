export function About() {
  return (
    <div className="page prose">
      <h1>How the classifier works</h1>
      <p>
        It sorts a person into one of three groups: cognitively normal (CN), mild cognitive
        impairment (MCI) or Alzheimer’s disease (AD). Three separate models each read one kind
        of data, and a fourth learns how much weight to give their answers.
      </p>

      <h2>The data</h2>
      <p>
        1,252 participants from the Alzheimer’s Disease Neuroimaging Initiative (ADNI): 415 CN,
        569 MCI and 268 AD. The models learned from 1,064 of them. The other 188 were held back
        for testing. This shared copy contains no participant records. Its examples are averages of
        training participants in each group.
      </p>
      <dl>
        <dt>MRI</dt>
        <dd>
          322 volume, area and thickness measurements made by FreeSurfer, read by a random
          forest.
        </dd>
        <dt>Genetics</dt>
        <dd>APOE genotype, read by a support vector machine.</dd>
        <dt>Clinical</dt>
        <dd>
          Age, sex, education, cognitive tests and a neurological exam. With cognitive tests it
          uses the average of three algorithms. Without them, a support vector machine.
        </dd>
      </dl>

      <h2>What to keep in mind</h2>
      <ul>
        <li>
          <strong>Some inputs overlap with the diagnosis.</strong> ADNI used MMSE and Logical
          Memory when enrolling and grouping participants, and FAQ describes the daily
          difficulties that define dementia. High accuracy with these tests is partly circular.
          The other two models leave them out.
        </li>
        <li>
          <strong>Cognitive tests do most of the work.</strong> Once they are included, MRI and
          genetics add almost nothing to accuracy. They matter more in the model without
          cognitive tests.
        </li>
        <li>
          <strong>APOE is a risk factor, not a diagnosis.</strong> There are only six genotypes
          here, so genetics alone cannot separate three groups well.
        </li>
        <li>
          <strong>It has only been tested on ADNI.</strong> ADNI volunteers are not typical of
          patients in general, and results elsewhere could be worse.
        </li>
        <li>
          <strong>An uploaded MRI is read less exactly.</strong> A neural network estimates the
          322 measurements from the image, instead of FreeSurfer making them. It learned from
          T1-weighted ADNI scans, so other kinds of MRI may give wrong results.
        </li>
        <li>
          <strong>The probabilities are model scores.</strong> They have not been checked as
          real-world risk.
        </li>
      </ul>

      <h2>Privacy</h2>
      <p>
        The app runs only on this computer. An uploaded image is held in memory until newer ones
        replace it or the app stops, and is never saved. Nothing you type is saved or sent
        elsewhere. The models were trained on ADNI data, which is shared under an agreement, so
        check its terms before passing this copy on.
      </p>
    </div>
  );
}
